from __future__ import annotations

import re
import os
import sys
import io
import warnings
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2


class OCRServiceError(Exception):
    """Raised when OCR extraction fails."""


@lru_cache(maxsize=1)
def get_ocr_engine() -> Any:
    cache_dir = get_paddle_cache_dir()
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache_dir))
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("FLAGS_use_mkldnn", "0")
    os.environ.setdefault("FLAGS_enable_pir_api", "0")
    warnings.filterwarnings("ignore", message="No ccache found.*")

    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            from paddleocr import PaddleOCR
    except ImportError as exc:
        raise OCRServiceError(
            "PaddleOCR is not installed in the Python environment running this app. "
            f"Run: {sys.executable} -m pip install -r requirements.txt"
        ) from exc

    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="en_PP-OCRv5_mobile_rec",
                text_det_limit_side_len=960,
                lang="en",
                device="cpu",
                enable_mkldnn=False,
                cpu_threads=4,
            )
    except Exception as exc:
        raise OCRServiceError(
            "PaddleOCR could not start. Make sure dependencies are installed and the first model download completed."
        ) from exc


def get_paddle_cache_dir() -> Path:
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        cache_dir = Path(local_app_data) / "ai-smart-document-scanner" / "paddlex_cache_v2"
    else:
        cache_dir = Path(__file__).resolve().parents[1] / ".paddlex_cache_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(image_path: Path) -> dict[str, Any]:
    engine = get_ocr_engine()
    image = cv2.imread(str(image_path))
    if image is None:
        raise OCRServiceError("OCR could not read the scanned image.")

    try:
        candidates = evaluate_orientations(engine, image_path, image)
    except Exception as exc:
        raise OCRServiceError("OCR extraction failed. Please try a clearer image.") from exc
    if not candidates:
        raise OCRServiceError("OCR extraction failed. Please try a clearer image.")

    best = max(candidates, key=lambda item: item["orientation_score"])
    if best["angle"] != 0:
        cv2.imwrite(str(image_path), best["image"])

    response = build_ocr_response(best["result"])
    if should_use_dense_page_fallback(image, response):
        dense_result = extract_dense_page_text(engine, image_path, best["image"])
        dense_response = build_ocr_response(dense_result)
        if len(dense_response["text"]) > len(response["text"]) * 1.15:
            response = dense_response

    response["orientation_angle"] = best["angle"]
    return response


def evaluate_orientations(engine: Any, image_path: Path, image: Any) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    first_result = engine.predict(str(image_path))
    first_score = score_orientation(first_result)
    candidates.append(
        {
            "angle": 0,
            "image": image,
            "result": first_result,
            "orientation_score": first_score,
        }
    )

    if first_score >= 5.5:
        return candidates

    rotations = [
        (90, cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)),
        (180, cv2.rotate(image, cv2.ROTATE_180)),
        (270, cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]

    for angle, rotated in rotations:
        temp_path = image_path.with_name(f"{image_path.stem}_rotate_{angle}.png")
        try:
            cv2.imwrite(str(temp_path), rotated)
            result = engine.predict(str(temp_path))
            candidates.append(
                {
                    "angle": angle,
                    "image": rotated,
                    "result": result,
                    "orientation_score": score_orientation(result),
                }
            )
        except Exception:
            continue
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    return candidates


def build_ocr_response(result: Any) -> dict[str, Any]:
    lines: list[str] = []
    confidences: list[float] = []
    seen_lines: set[str] = set()

    if result:
        for page in result:
            page_lines, page_confidences = parse_ocr_page(page)
            for line, confidence in zip(page_lines, page_confidences):
                key = normalize_line_key(line)
                if key and key not in seen_lines:
                    lines.append(line)
                    confidences.append(confidence)
                    seen_lines.add(key)

    cleaned = clean_text("\n".join(lines))
    if not cleaned:
        raise OCRServiceError("No readable text was detected in this document.")

    average_confidence = round(sum(confidences) / len(confidences), 3) if confidences else 0.0
    return {
        "text": cleaned,
        "lines": lines,
        "average_confidence": average_confidence,
    }


def normalize_line_key(line: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", line.lower())


def should_use_dense_page_fallback(image: Any, response: dict[str, Any]) -> bool:
    height, width = image.shape[:2]
    page_is_large = max(height, width) >= 1600
    few_lines_for_page = len(response["lines"]) < 18
    short_text_for_page = len(response["text"]) < 1800
    return page_is_large and (few_lines_for_page or short_text_for_page)


def extract_dense_page_text(engine: Any, image_path: Path, image: Any) -> list[Any]:
    height = image.shape[0]
    chunks = split_image_vertically(image, parts=2, overlap_ratio=0.10)
    merged_pages = []

    for index, chunk in enumerate(chunks):
        temp_path = image_path.with_name(f"{image_path.stem}_chunk_{index}.png")
        try:
            cv2.imwrite(str(temp_path), chunk)
            result = engine.predict(str(temp_path))
            merged_pages.extend(result or [])
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    return merged_pages


def split_image_vertically(image: Any, parts: int = 3, overlap_ratio: float = 0.08) -> list[Any]:
    height = image.shape[0]
    chunk_height = max(height // parts, 1)
    overlap = int(chunk_height * overlap_ratio)
    chunks = []

    for index in range(parts):
        start = max(index * chunk_height - overlap, 0)
        end = min((index + 1) * chunk_height + overlap, height)
        if index == parts - 1:
            end = height
        chunks.append(image[start:end, :])

    return chunks


def score_orientation(result: Any) -> float:
    details = []
    if result:
        for page in result:
            details.extend(parse_ocr_page_details(page))

    meaningful = [item for item in details if is_meaningful_text(item["text"]) and item["confidence"] >= 0.45]
    if not meaningful:
        return 0.0

    total_chars = sum(len(item["text"]) for item in meaningful)
    horizontal_chars = sum(
        len(item["text"])
        for item in meaningful
        if item["width"] >= item["height"] * 1.15
    )
    vertical_chars = sum(
        len(item["text"])
        for item in meaningful
        if item["height"] > item["width"] * 1.15
    )
    average_confidence = sum(item["confidence"] for item in meaningful) / len(meaningful)
    horizontal_ratio = horizontal_chars / max(total_chars, 1)
    vertical_ratio = vertical_chars / max(total_chars, 1)

    return (
        horizontal_ratio * 5.0
        + average_confidence * 2.0
        + min(len(meaningful) / 6.0, 1.0)
        + min(total_chars / 120.0, 1.0)
        - vertical_ratio * 3.0
    )


def parse_ocr_page(page: Any) -> tuple[list[str], list[float]]:
    """Supports both PaddleOCR 3.x dict-style results and older 2.x list results."""
    lines: list[str] = []
    confidences: list[float] = []

    if hasattr(page, "get"):
        for item in parse_ocr_page_details(page):
            if is_meaningful_text(item["text"]):
                lines.append(item["text"])
                confidences.append(item["confidence"])
        return lines, confidences

    if isinstance(page, list):
        for item in page:
            if len(item) < 2:
                continue
            text, confidence = item[1]
            if is_meaningful_text(text):
                lines.append(text.strip())
                confidences.append(float(confidence))

    return lines, confidences


def parse_ocr_page_details(page: Any) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []

    if hasattr(page, "get"):
        texts = page.get("rec_texts") or []
        scores = page.get("rec_scores") or []
        boxes = page.get("rec_boxes")
        if boxes is None:
            boxes = []

        for index, text in enumerate(texts):
            if not text or not str(text).strip():
                continue
            confidence = float(scores[index]) if index < len(scores) else 0.0
            width, height = box_size(boxes[index]) if index < len(boxes) else (0, 0)
            details.append(
                {
                    "text": str(text).strip(),
                    "confidence": confidence,
                    "width": width,
                    "height": height,
                }
            )

    return details


def box_size(box: Any) -> tuple[int, int]:
    values = [int(value) for value in box]
    if len(values) >= 4:
        x1, y1, x2, y2 = values[:4]
        return abs(x2 - x1), abs(y2 - y1)
    return 0, 0


def is_meaningful_text(text: str) -> bool:
    text = str(text).strip()
    if not text:
        return False
    alnum_count = sum(char.isalnum() for char in text)
    if alnum_count >= 2:
        return True
    return len(text) >= 2 and any(char in text for char in "-—")
