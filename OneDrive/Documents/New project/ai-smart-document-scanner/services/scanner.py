from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


class ScannerError(Exception):
    """Raised when document scanning fails."""


def order_points(points: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1)

    rect[0] = points[np.argmin(sums)]
    rect[2] = points[np.argmax(sums)]
    rect[1] = points[np.argmin(diffs)]
    rect[3] = points[np.argmax(diffs)]
    return rect


def four_point_transform(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    rect = order_points(points)
    top_left, top_right, bottom_right, bottom_left = rect

    width_a = np.linalg.norm(bottom_right - bottom_left)
    width_b = np.linalg.norm(top_right - top_left)
    max_width = int(max(width_a, width_b))

    height_a = np.linalg.norm(top_right - bottom_right)
    height_b = np.linalg.norm(top_left - bottom_left)
    max_height = int(max(height_a, height_b))

    destination = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )

    matrix = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def resize_for_detection(image: np.ndarray, height: int = 700) -> Tuple[np.ndarray, float]:
    ratio = image.shape[0] / float(height)
    width = int(image.shape[1] / ratio)
    resized = cv2.resize(image, (width, height))
    return resized, ratio


def find_document_contour(image: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)

    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        area = cv2.contourArea(approx)

        if len(approx) == 4 and area > 10000:
            return approx.reshape(4, 2)

    return None


def enhance_document(image: np.ndarray) -> np.ndarray:
    image = resize_for_output(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)#fastNlMeansDenoising works better on grayscale images, and adaptiveThreshold needs a single channel input
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)#src, dst, h, templateWindowSize, searchWindowSize
    #fastNlMeansDenoising means it finds similar patches in the image and averages them to reduce noise while preserving edges. 
    #adaptiveThreshold means it converts the image to a binary image by calculating a threshold for small regions of the image, 
    thresholded = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        12,
    )
    return thresholded


def resize_for_output(image: np.ndarray, max_side: int = 2200) -> np.ndarray:
    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_side:
        return image

    scale = max_side / float(longest_side)
    new_width = int(width * scale)
    new_height = int(height * scale)
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def scan_document(input_path: Path, output_path: Path, allow_fallback: bool = True) -> tuple[Path, Optional[str]]:
    image = cv2.imread(str(input_path))
    if image is None:
        raise ScannerError("Unable to read the uploaded image. Please try another file.")

    resized, ratio = resize_for_detection(image)
    contour = find_document_contour(resized)
    warning = None

    if contour is None:
        if not allow_fallback:
            raise ScannerError("No clear document boundary was found. Try a brighter, flatter photo.")
        corrected = image.copy()
        warning = "No clear document boundary was found, so the app enhanced the full image."
    else:
        corrected = four_point_transform(image, contour * ratio)

    enhanced = enhance_document(corrected)
    success = cv2.imwrite(str(output_path), enhanced)
    if not success:
        raise ScannerError("Could not save the scanned document image.")

    return output_path, warning
