"""Tests for isolated SVG worker communication and validation."""

import sys
from pathlib import Path
from runpy import run_path

import pytest

from docling_japanese_books.config import SvgConfig
from docling_japanese_books.svg_converter import (
    SvgValidationError,
    SvgWorkerClient,
    validate_svg,
)

WORKER = run_path(
    Path(__file__).parents[1] / "workers/unlimited_svg/worker.py",
    run_name="unlimited_svg_worker_test",
)


def _write_fake_worker(path: Path, response: str) -> None:
    path.write_text(
        """
import json
import sys
import time

print(json.dumps({"event": "ready", "model": "test"}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request.get("event") == "shutdown":
        raise SystemExit(0)
"""
        + response,
        encoding="utf-8",
    )


def test_validate_svg_accepts_safe_markup() -> None:
    svg = validate_svg(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
        '<defs><linearGradient id="paint"/></defs>'
        '<path d="M0 0L10 10" stroke="url(#paint)"/></svg>'
    )

    assert svg.startswith("<svg")
    assert "<path" in svg


@pytest.mark.parametrize(
    "svg",
    [
        "<html/>",
        '<!DOCTYPE svg><svg xmlns="http://www.w3.org/2000/svg"/>',
        '<svg><script>alert("x")</script></svg>',
        '<svg><image onload="alert(1)"/></svg>',
        '<svg><image href="https://example.com/image.png"/></svg>',
        '<svg><rect style="fill:url(https://example.com/paint)"/></svg>',
    ],
)
def test_validate_svg_rejects_unsafe_or_invalid_markup(svg: str) -> None:
    with pytest.raises(SvgValidationError):
        validate_svg(svg)


def test_worker_requires_immutable_remote_revision(tmp_path: Path) -> None:
    resolve_model = WORKER["resolve_model"]

    with pytest.raises(ValueError, match="40-character commit hash"):
        resolve_model("baidu/Unlimited-SVG", "main")

    assert resolve_model(str(tmp_path), "") == str(tmp_path.resolve())


def test_worker_client_converts_and_atomically_stores_svg(tmp_path: Path) -> None:
    worker = tmp_path / "worker.py"
    _write_fake_worker(
        worker,
        """
    request_id = request["id"]
    print(json.dumps({
        "id": request_id,
        "success": True,
        "svg": '<svg xmlns="http://www.w3.org/2000/svg"><circle r="2"/></svg>',
    }), flush=True)
""",
    )
    source = tmp_path / "source.png"
    source.write_bytes(b"image")
    output = tmp_path / "image.svg"
    settings = SvgConfig(
        worker_python=sys.executable,
        worker_script=str(worker),
        timeout_seconds=2,
    )

    with SvgWorkerClient(settings) as client:
        result = client.convert(source, output)

    assert result.success is True
    assert result.svg_path == output
    assert result.svg_hash
    assert output.is_file()
    assert validate_svg(output.read_text(encoding="utf-8"))


def test_worker_client_reports_model_failure(tmp_path: Path) -> None:
    worker = tmp_path / "worker.py"
    _write_fake_worker(
        worker,
        """
    print(json.dumps({
        "id": request["id"],
        "success": False,
        "error": "generation failed",
    }), flush=True)
""",
    )
    source = tmp_path / "source.png"
    source.write_bytes(b"image")
    settings = SvgConfig(
        worker_python=sys.executable,
        worker_script=str(worker),
        timeout_seconds=2,
    )

    with SvgWorkerClient(settings) as client:
        result = client.convert(source, tmp_path / "image.svg")

    assert result.success is False
    assert result.error == "generation failed"
    assert not (tmp_path / "image.svg").exists()


def test_worker_client_reports_timeout(tmp_path: Path) -> None:
    worker = tmp_path / "worker.py"
    _write_fake_worker(
        worker,
        """
    time.sleep(0.2)
""",
    )
    source = tmp_path / "source.png"
    source.write_bytes(b"image")
    settings = SvgConfig(
        worker_python=sys.executable,
        worker_script=str(worker),
        timeout_seconds=0.05,
    )

    with SvgWorkerClient(settings) as client:
        result = client.convert(source, tmp_path / "image.svg")

    assert result.success is False
    assert "within 0.05s" in (result.error or "")
