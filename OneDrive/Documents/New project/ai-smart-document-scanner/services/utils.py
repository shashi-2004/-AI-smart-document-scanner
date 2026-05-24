from __future__ import annotations

import base64
import binascii
import re
import uuid
from pathlib import Path
from typing import Iterable

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


class ValidationError(Exception):
    """Raised when user input or uploaded files are invalid."""


def ensure_directories(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def make_safe_filename(filename: str) -> str:
    safe_name = secure_filename(filename)
    suffix = Path(safe_name).suffix.lower() or ".jpg"
    stem = Path(safe_name).stem or "document"
    return f"{stem}_{uuid.uuid4().hex[:12]}{suffix}"


def save_upload(file: FileStorage, upload_dir: Path) -> Path:
    if not file or not file.filename:
        raise ValidationError("Please select an image before submitting.")

    if not is_allowed_file(file.filename):
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValidationError(f"Invalid file type. Allowed image formats: {allowed}.")

    filename = make_safe_filename(file.filename)
    output_path = upload_dir / filename
    file.save(output_path)
    return output_path


def save_camera_image(data_url: str, upload_dir: Path) -> Path:
    if not data_url:
        raise ValidationError("No camera image was received.")

    match = re.match(r"^data:image/(?P<ext>png|jpeg|jpg|webp);base64,(?P<data>.+)$", data_url)
    if not match:
        raise ValidationError("Camera image format is invalid.")

    extension = "jpg" if match.group("ext") == "jpeg" else match.group("ext")
    try:
        image_bytes = base64.b64decode(match.group("data"), validate=True)
    except binascii.Error as exc:
        raise ValidationError("Captured camera image data is invalid.") from exc
    if not image_bytes:
        raise ValidationError("Captured camera image is empty.")

    filename = f"camera_capture_{uuid.uuid4().hex[:12]}.{extension}"
    output_path = upload_dir / filename
    output_path.write_bytes(image_bytes)
    return output_path


def static_relative_path(path: Path, static_dir: Path) -> str:
    return path.resolve().relative_to(static_dir.resolve()).as_posix()


def write_text_export(text: str, summary: str, output_path: Path) -> Path:
    content = [
        "AI Smart Document Scanner and OCR Assistant",
        "",
        "Extracted Text",
        "--------------",
        text.strip() or "No text extracted.",
        "",
        "AI Summary",
        "----------",
        summary.strip() or "No summary generated.",
        "",
    ]
    output_path.write_text("\n".join(content), encoding="utf-8")
    return output_path
