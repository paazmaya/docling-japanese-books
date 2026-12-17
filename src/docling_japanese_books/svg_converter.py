"""Isolated Unlimited-SVG worker client and SVG validation."""

import json
import logging
import os
import queue
import re
import subprocess
import threading
import uuid
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import SvgConfig

_MAX_SVG_BYTES = 10 * 1024 * 1024
_MAX_SVG_ELEMENTS = 100_000


@dataclass(frozen=True)
class SvgConversionResult:
    """Result of one best-effort SVG conversion."""

    success: bool
    svg_path: Path | None = None
    svg_hash: str | None = None
    error: str | None = None


class SvgValidationError(ValueError):
    """Raised when generated SVG is invalid or unsafe."""


def _local_name(qualified_name: str) -> str:
    return qualified_name.split("}")[-1].lower()


def _validate_url_reference(value: str) -> None:
    for reference in re.findall(r"url\(([^)]*)\)", value, re.I):
        target = reference.strip()
        if len(target) >= 2 and target[0] == target[-1] and target[0] in "'\"":
            target = target[1:-1].strip()
        if not target.startswith("#"):
            raise SvgValidationError(
                "Generated SVG contains a URL-bearing style or attribute"
            )


def _validate_svg_element(element: ElementTree.Element) -> None:
    if not isinstance(element.tag, str):
        return
    tag = _local_name(element.tag)
    if tag in {"script", "foreignobject", "style", "iframe", "object", "embed"}:
        raise SvgValidationError(f"Generated SVG contains forbidden <{tag}> content")

    for name, value in element.attrib.items():
        attribute = _local_name(name)
        if attribute.startswith("on"):
            raise SvgValidationError(
                f"Generated SVG contains forbidden event attribute {name}"
            )
        if attribute == "href" and not value.strip().startswith("#"):
            raise SvgValidationError(
                "Generated SVG contains an external resource reference"
            )
        _validate_url_reference(value)


def validate_svg(svg: str) -> str:
    """Parse, sanitize, and serialize generated SVG markup."""
    encoded_size = len(svg.encode("utf-8"))
    if encoded_size > _MAX_SVG_BYTES:
        raise SvgValidationError("Generated SVG exceeds the 10 MB safety limit")
    if "<!DOCTYPE" in svg.upper() or "<!ENTITY" in svg.upper():
        raise SvgValidationError("Generated SVG contains a forbidden declaration")

    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError as exc:
        raise SvgValidationError(f"Generated output is not valid XML: {exc}") from exc

    elements = list(root.iter())
    if len(elements) > _MAX_SVG_ELEMENTS:
        raise SvgValidationError("Generated SVG contains too many elements")
    if _local_name(root.tag) != "svg":
        raise SvgValidationError("Generated output does not have an SVG root")
    namespace_match = re.match(r"^\{([^}]+)}svg$", root.tag)
    if namespace_match:
        ElementTree.register_namespace("", namespace_match.group(1))

    for element in elements:
        _validate_svg_element(element)

    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=True)


class SvgWorkerClient:
    """Client for the long-lived Unlimited-SVG worker subprocess."""

    def __init__(self, settings: SvgConfig) -> None:
        self.logger = logging.getLogger(__name__)
        self.settings = settings
        self._process: subprocess.Popen[str] | None = None
        self._responses: queue.Queue[dict[str, Any]] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._closed = False

    @property
    def model(self) -> str:
        """Return the configured model identifier."""
        return self.settings.model

    def __enter__(self) -> "SvgWorkerClient":
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def start(self) -> None:
        """Start the isolated worker and wait for model readiness."""
        if self._process is not None:
            return
        self._closed = False
        python_path = self._resolve_path(self.settings.worker_python)
        worker_path = self._resolve_path(self.settings.worker_script)
        if not python_path.is_file():
            raise RuntimeError(
                "Unlimited-SVG worker environment is missing. "
                "Create workers/unlimited_svg/.venv as documented before using --svg."
            )
        if not os.access(python_path, os.X_OK):
            raise RuntimeError(f"SVG worker Python is not executable: {python_path}")
        if not worker_path.is_file():
            raise RuntimeError(f"SVG worker script is missing: {worker_path}")

        self._process = subprocess.Popen(
            [
                str(python_path),
                str(worker_path),
                "--model",
                self.settings.model,
                "--model-revision",
                self.settings.model_revision,
                *(["--trust-remote-code"] if self.settings.trust_remote_code else []),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        if self._process.stdout is None or self._process.stdin is None:
            self.close()
            raise RuntimeError("Failed to open SVG worker communication channels")

        self._reader = threading.Thread(
            target=self._read_responses,
            args=(self._process.stdout,),
            name="unlimited-svg-worker-reader",
            daemon=True,
        )
        self._reader.start()
        try:
            ready = self._get_response(self.settings.timeout_seconds)
        except Exception:
            self.close()
            raise
        if ready.get("event") != "ready":
            self.close()
            raise RuntimeError(
                f"SVG worker failed to start: {ready.get('error', ready)}"
            )

    def convert(self, image_path: Path, output_path: Path) -> SvgConversionResult:
        """Convert one image and atomically save a validated SVG."""
        if not self._process or self._process.poll() is not None:
            return SvgConversionResult(success=False, error="SVG worker is not running")

        request_id = uuid.uuid4().hex
        request = {
            "id": request_id,
            "image_path": str(image_path.resolve()),
            "temperature": self.settings.temperature,
            "max_new_tokens": self.settings.max_new_tokens,
        }
        try:
            self._send(request)
            response = self._get_response(self.settings.timeout_seconds)
            if response.get("event") == "worker_exited":
                raise RuntimeError("SVG worker exited before completing the request")
            if response.get("id") != request_id:
                raise RuntimeError("SVG worker returned an out-of-order response")
            if not response.get("success"):
                return SvgConversionResult(
                    success=False,
                    error=str(response.get("error", "SVG conversion failed")),
                )

            svg = validate_svg(str(response.get("svg", "")))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
            temporary_path.write_text(svg, encoding="utf-8")
            temporary_path.replace(output_path)

            import hashlib

            return SvgConversionResult(
                success=True,
                svg_path=output_path,
                svg_hash=hashlib.sha256(svg.encode("utf-8")).hexdigest(),
            )
        except (OSError, queue.Empty, RuntimeError, SvgValidationError) as exc:
            self.logger.error("SVG conversion failed for %s: %s", image_path, exc)
            if isinstance(exc, TimeoutError):
                self.close()
            return SvgConversionResult(success=False, error=str(exc))

    def close(self) -> None:
        """Stop the worker without hanging document shutdown."""
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process is None:
            return

        if process.poll() is None:
            try:
                self._send({"event": "shutdown"})
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        self._process = None
        if self._reader and self._reader.is_alive():
            self._reader.join(timeout=1)

    def _send(self, payload: dict[str, Any]) -> None:
        if self._process is None or self._process.stdin is None:
            raise RuntimeError("SVG worker stdin is unavailable")
        self._process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._process.stdin.flush()

    def _get_response(self, timeout: float) -> dict[str, Any]:
        try:
            return self._responses.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(
                f"SVG worker did not respond within {timeout:g}s"
            ) from exc

    def _read_responses(self, stdout: Any) -> None:
        try:
            for line in stdout:
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    self.logger.error("SVG worker emitted invalid protocol output")
                    continue
                if isinstance(message, dict):
                    self._responses.put(message)
        finally:
            self._responses.put({"event": "worker_exited"})

    @staticmethod
    def _resolve_path(path: str) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        return candidate.resolve()
