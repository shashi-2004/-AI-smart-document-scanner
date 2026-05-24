from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, render_template, request, send_from_directory, url_for

from services.ai_summary import AISummaryError, summarize_text
from services.ocr_service import OCRServiceError, extract_text
from services.scanner import ScannerError, scan_document
from services.utils import (
    ValidationError,
    ensure_directories,
    save_camera_image,
    save_upload,
    static_relative_path,
    write_text_export,
)


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"
PROCESSED_DIR = STATIC_DIR / "processed"


def create_app() -> Flask:
    load_dotenv()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
    app.config["UPLOAD_DIR"] = UPLOAD_DIR
    app.config["PROCESSED_DIR"] = PROCESSED_DIR
    ensure_directories([UPLOAD_DIR, PROCESSED_DIR])

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/favicon.ico")
    def favicon():
        return Response(status=204)

    @app.post("/upload")
    def upload_document():
        try:
            image_path = save_upload(request.files.get("document"), UPLOAD_DIR)
            return process_document(image_path)
        except ValidationError as exc:
            return render_error(str(exc), 400)

    @app.post("/camera-capture")
    def camera_capture():
        try:
            image_path = save_camera_image(request.form.get("camera_image", ""), UPLOAD_DIR)
            return process_document(image_path)
        except ValidationError as exc:
            return render_error(str(exc), 400)

    @app.get("/download/text/<path:filename>")
    def download_text(filename: str):
        return send_from_directory(PROCESSED_DIR, filename, as_attachment=True)

    @app.get("/download/image/<path:filename>")
    def download_image(filename: str):
        return send_from_directory(PROCESSED_DIR, filename, as_attachment=True)

    @app.errorhandler(413)
    def file_too_large(_error):
        return render_error("Uploaded file is too large. Please use a smaller image.", 413)

    @app.errorhandler(404)
    def not_found(_error):
        return render_error("The requested page was not found.", 404)

    @app.errorhandler(500)
    def internal_error(_error):
        return render_error("Something went wrong. Please try again with another image.", 500)

    def process_document(image_path: Path):
        scanned_name = f"{image_path.stem}_scanned.png"
        scanned_path = PROCESSED_DIR / scanned_name

        try:
            scanned_path, scanner_warning = scan_document(image_path, scanned_path)
            ocr_result = extract_text(scanned_path)
        except (ScannerError, OCRServiceError) as exc:
            return render_error(str(exc), 422)

        summary_warning = None
        try:
            summary = summarize_text(ocr_result["text"])
        except AISummaryError as exc:
            summary = "AI summary could not be generated. The extracted OCR text is still available below."
            summary_warning = str(exc)

        text_name = f"{image_path.stem}_result.txt"
        text_path = write_text_export(ocr_result["text"], summary, PROCESSED_DIR / text_name)

        return render_template(
            "result.html",
            original_url=url_for("static", filename=static_relative_path(image_path, STATIC_DIR)),
            scanned_url=url_for("static", filename=static_relative_path(scanned_path, STATIC_DIR)),
            text_download=url_for("download_text", filename=text_path.name),
            image_download=url_for("download_image", filename=scanned_path.name),
            extracted_text=ocr_result["text"],
            average_confidence=ocr_result["average_confidence"],
            summary=summary,
            scanner_warning=scanner_warning,
            summary_warning=summary_warning,
        )

    def render_error(message: str, status_code: int = 400):
        return render_template("error.html", message=message), status_code

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug, use_reloader=False)
