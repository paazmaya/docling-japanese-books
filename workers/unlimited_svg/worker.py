#!/usr/bin/env python3
"""Long-lived worker for the upstream Unlimited-SVG Transformers runtime."""

import argparse
import json
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from xml.etree import ElementTree

FULL_MODEL_REVISION_PATTERN = re.compile(r"[0-9a-fA-F]{40}")


def flatten_alpha(image: Any) -> Any:
    """Composite transparency onto white before the model sees the image."""
    from PIL import Image

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image(image_path: Path, destination: Path) -> None:
    """Normalize an input using Unlimited-SVG's 2048 px global-view convention."""
    from PIL import Image, ImageOps

    with Image.open(image_path) as image:
        normalized = flatten_alpha(ImageOps.exif_transpose(image))
        ImageOps.pad(
            normalized,
            (2048, 2048),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        ).save(destination)


def resolve_model(model_name: str, model_revision: str) -> str:
    """Resolve a local model or a remotely pinned Hugging Face snapshot."""
    from huggingface_hub import snapshot_download

    if Path(model_name).exists():
        return str(Path(model_name).resolve())
    if FULL_MODEL_REVISION_PATTERN.fullmatch(model_revision) is None:
        raise ValueError(
            "Remote model loading requires a full 40-character commit hash"
        )
    return snapshot_download(model_name, revision=model_revision)


def load_model(
    model_name: str, model_revision: str, trust_remote_code: bool
) -> tuple[Any, Any]:
    """Load the tokenizer and BF16 model on the worker's sole CUDA device."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Unlimited-SVG requires an NVIDIA CUDA device with BF16 support"
        )
    capability = torch.cuda.get_device_capability()
    if capability < (8, 0):
        raise RuntimeError(
            "Unlimited-SVG requires a BF16-capable NVIDIA GPU (Ampere or newer)"
        )

    model_path = resolve_model(model_name, model_revision)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    options: dict[str, Any] = {"low_cpu_mem_usage": True}
    weights = list(Path(model_path).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            if shard.metadata() is None:
                options = {
                    "low_cpu_mem_usage": False,
                    "state_dict": load_file(weights[0]),
                }

    model = (
        AutoModel.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            **options,
        )
        .eval()
        .cuda()
    )
    original_generate = model.generate

    def generate(*args: Any, **kwargs: Any) -> Any:
        generation = model._svg_generation
        kwargs.update(
            max_new_tokens=generation["max_new_tokens"],
            no_repeat_ngram_size=0,
            do_sample=generation["temperature"] > 0,
            repetition_penalty=1,
        )
        if generation["temperature"] > 0:
            kwargs["temperature"] = generation["temperature"]
        else:
            kwargs.pop("temperature", None)
        return original_generate(*args, **kwargs)

    model._svg_generation = {"temperature": 0.0, "max_new_tokens": 30000}
    model.generate = generate
    return tokenizer, model


def extract_svg(raw: str) -> str:
    """Return one complete SVG from model output."""
    match = re.search(r"<svg\b.*?</svg>", raw, flags=re.DOTALL | re.IGNORECASE)
    if match is None:
        raise RuntimeError("Model returned incomplete or missing SVG markup")
    svg = match.group()
    ElementTree.fromstring(svg)
    return svg


def convert_request(
    request: dict[str, Any], tokenizer: Any, model: Any
) -> dict[str, Any]:
    """Run one worker conversion request."""
    import torch

    request_id = request["id"]
    image_path = Path(request["image_path"])
    if not image_path.is_file():
        return {
            "id": request_id,
            "success": False,
            "error": f"Input image does not exist: {image_path}",
        }

    temperature = float(request.get("temperature", 0.0))
    max_new_tokens = int(request.get("max_new_tokens", 30000))

    try:
        model._svg_generation = {
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
        }
        with TemporaryDirectory(prefix="unlimited-svg-") as directory:
            prepared = Path(directory) / "input.png"
            prepare_image(image_path, prepared)
            with redirect_stdout(sys.stderr), torch.inference_mode():
                raw = model.infer(
                    tokenizer,
                    prompt="<image> SVG:",
                    image_file=str(prepared),
                    output_path=directory,
                    base_size=2048,
                    image_size=2048,
                    crop_mode=False,
                    eval_mode=True,
                )
        return {
            "id": request_id,
            "success": True,
            "svg": extract_svg(str(raw)),
        }
    except Exception as exc:
        return {
            "id": request_id,
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def send(payload: dict[str, Any]) -> None:
    """Write one protocol response."""
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def main() -> int:
    """Load once, then handle JSON-lines conversion requests."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="baidu/Unlimited-SVG")
    parser.add_argument("--model-revision", default="")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    try:
        with redirect_stdout(sys.stderr):
            tokenizer, model = load_model(
                args.model,
                args.model_revision,
                args.trust_remote_code,
            )
    except Exception as exc:
        send({"event": "startup_failed", "error": f"{type(exc).__name__}: {exc}"})
        return 1

    send(
        {
            "event": "ready",
            "model": args.model,
            "model_revision": args.model_revision,
            "trust_remote_code": args.trust_remote_code,
        }
    )
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            send({"event": "protocol_error", "error": str(exc)})
            continue
        if not isinstance(request, dict):
            send({"event": "protocol_error", "error": "Request must be an object"})
            continue
        if request.get("event") == "shutdown":
            return 0
        if "id" not in request or "image_path" not in request:
            send({"event": "protocol_error", "error": "Missing id or image_path"})
            continue
        send(convert_request(request, tokenizer, model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
