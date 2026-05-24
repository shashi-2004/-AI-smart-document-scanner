# AI Smart Document Scanner and OCR Assistant

A Flask-based college project that scans document images, extracts text using PaddleOCR, and summarizes the extracted content using Groq or OpenAI.

This project is intentionally simple, practical, and viva-friendly. It demonstrates web development, computer vision, OCR, AI API integration, file handling, and deployment basics.

## Topics Used

- Python web development
- Flask routing and request handling
- HTML, CSS, JavaScript, and Bootstrap 5
- Browser Camera API
- Image upload and local filesystem storage
- Computer vision using OpenCV
- Edge detection and contour detection
- Perspective transformation
- Automatic OCR orientation correction
- Image preprocessing and enhancement
- OCR using PaddleOCR
- AI summarization using LLM APIs
- Environment variables using `.env`
- Basic security for file uploads
- Docker-based deployment
- Railway-ready deployment configuration

## Technologies Used

| Area | Technology | Purpose |
| --- | --- | --- |
| Backend | Flask | Handles web routes, uploads, processing, and result pages |
| Language | Python 3.11+ | Main programming language |
| Computer Vision | OpenCV | Document detection, edge detection, contour finding, perspective correction |
| Numerical Processing | NumPy | Matrix and point calculations for image transformation |
| OCR | PaddleOCR | Extracts printed text from scanned document images |
| Orientation Fix | PaddleOCR confidence + OpenCV rotation | Detects rotated scanned pages and rotates them into correct reading order |
| Image Handling | Pillow | Image utility support |
| AI Summary | Groq API or OpenAI API | Summarizes OCR text into simple points |
| Frontend | HTML, CSS, JavaScript | User interface and camera capture |
| UI Framework | Bootstrap 5 | Responsive professional layout |
| Config | python-dotenv | Loads API keys and settings from `.env` |
| HTTP Client | requests | Sends summarization requests to AI APIs |
| Deployment | Docker | Runs the app in a portable container |
| Hosting | Railway | Cloud deployment using Docker and `$PORT` |

## Features

- Upload document images
- Capture document images using the browser camera
- Validate allowed file types
- Secure uploaded filenames
- Detect document boundaries
- Correct document perspective
- Enhance scanned image
- Extract OCR text and confidence score
- Generate AI summary and key points
- Show original image and scanned image
- Download extracted text as `.txt`
- Download scanned image
- Handle upload, scanning, OCR, and AI errors

## Project Structure

```text
ai-smart-document-scanner/
    app.py
    requirements.txt
    .env.example
    Dockerfile
    railway.json
    setup_and_run.ps1
    README.md

    static/
        css/
            style.css
        js/
            camera.js
        uploads/
        processed/

    templates/
        index.html
        result.html
        error.html

    services/
        scanner.py
        ocr_service.py
        ai_summary.py
        utils.py
```

## Main Workflow

1. User uploads a document image or captures one from the camera.
2. Flask validates the image and saves it locally.
3. OpenCV scans the document using edge detection and contour detection.
4. The detected document is perspective-corrected.
5. The corrected image is enhanced for OCR.
6. PaddleOCR extracts text and confidence scores.
7. Groq or OpenAI summarizes the extracted text.
8. The result page displays images, OCR text, summary, and download buttons.

## Document Detection Pipeline

The document scanner is implemented in `services/scanner.py`.

### 1. Grayscale Conversion

The uploaded color image is converted to grayscale.

Why used:

- Edge detection works better on single-channel images.
- It reduces unnecessary color information.
- It makes processing faster and simpler.

### 2. Gaussian Blur

Gaussian blur is applied before edge detection.

Why used:

- Camera images often contain noise.
- Noise can create false edges.
- Blurring smooths small unwanted details while keeping major document edges.

### 3. Canny Edge Detection

Canny edge detection finds strong edges in the image.

Why used:

- A document usually has a rectangular boundary.
- Canny is reliable for detecting sharp paper borders.
- It helps convert the image into a form where contours can be found.

### 4. Contour Detection

OpenCV finds contours from the edge image.

Why used:

- Contours represent connected boundaries.
- The document border usually appears as one of the largest contours.
- This allows the app to locate the document area.

### 5. Largest Quadrilateral Detection

The app sorts contours by area and checks for a contour with four corners using `cv2.approxPolyDP`.

Why used:

- A document page is usually rectangular.
- A rectangle has four corners.
- The largest four-point contour is likely to be the document.

### 6. Corner Ordering

The four detected points are ordered as:

```text
top-left
top-right
bottom-right
bottom-left
```

Why used:

- Perspective correction needs points in a fixed order.
- Wrong ordering can rotate, flip, or distort the scanned output.

### 7. Perspective Correction

The app uses `cv2.getPerspectiveTransform` and `cv2.warpPerspective`.

Why used:

- Camera photos are often tilted.
- Perspective transform converts the tilted document into a flat scanned view.
- This makes OCR more accurate.

### 8. Image Enhancement

The corrected document is denoised and adaptive thresholding is applied.

Why used:

- OCR works better on high-contrast text.
- Adaptive thresholding handles uneven lighting.
- The final result looks like a black-and-white scanned document.

## OCR Extraction

OCR is implemented in `services/ocr_service.py`.

Technology used:

```text
PaddleOCR
```

Why PaddleOCR is used:

- It works well on real-world document images.
- It supports text detection and text recognition.
- It provides confidence scores.
- It is more powerful than very basic OCR tools for camera-captured documents.

OCR steps:

1. Load PaddleOCR once using cache.
2. Run OCR on the scanned image.
3. Check OCR confidence and text-box direction.
4. Rotate the scanned image if the text is sideways.
5. Extract recognized text lines.
6. Extract confidence scores.
7. Clean extra spaces and blank lines.
8. Return final text and average confidence.

Important note:

PaddleOCR downloads model files the first time it runs. The first OCR request may take longer than later requests.

This project disables PaddleOCR's extra document orientation, document unwarping, and text-line orientation models because OpenCV already performs the document scanning and perspective correction. This makes OCR startup lighter and avoids unnecessary model loading during college demos.

The app also passes `enable_mkldnn=False` to PaddleOCR for better Windows CPU compatibility. This avoids a known oneDNN/PIR runtime issue that can appear on some Windows systems.

For better dense-page accuracy, the scanner caps very large scanned images to a practical maximum size before OCR. The OCR service uses the faster `PP-OCRv5_mobile_det` detector, a balanced text detection side length of `960` pixels, and the English recognition model `en_PP-OCRv5_mobile_rec`. PaddleOCR models are stored in Windows Local AppData under a fresh cache folder so OneDrive does not lock model files.

For full book pages or pages with small paragraph text, the OCR service also has a dense-page fallback. If the first OCR pass returns too few lines or too little text, the app splits the scanned page into two overlapping vertical sections and OCRs those sections separately. This improves extraction for small text near the bottom of a page without making every upload run four or five full OCR passes.

## Rotated Image Reading Order Fix

Problem:

When a user uploads a tilted or sideways document, the perspective correction can still produce a scanned image where the text is rotated by 90, 180, or 270 degrees. OCR may still detect text, but it can read lines in the wrong order.

Example issue:

```text
is what matters most.
What we do today
we are born again.
Each morning,
— Buddha
```

Correct output:

```text
Each morning,
we are born again.
What we do today
is what matters most.
— Buddha
```

Technology used for the fix:

- OpenCV `cv2.rotate`
- PaddleOCR recognized text boxes
- PaddleOCR confidence scores
- Custom orientation scoring logic in Python

How the fix works:

1. The scanner first creates the cleaned scanned image.
2. The OCR service first checks the normal `0` degree orientation.
3. If the text boxes already look horizontal and readable, it skips extra rotation checks for speed.
4. If the first result looks sideways, the OCR service tests `90`, `180`, and `270` degrees.
5. For each tested orientation, PaddleOCR returns recognized text, confidence scores, and text bounding boxes.
6. The app checks whether the detected text boxes are mostly horizontal or vertical.
7. The app gives a higher score to the orientation with:
   - More horizontal text boxes
   - Higher OCR confidence
   - More meaningful text lines
   - More readable characters
8. The best orientation is selected.
9. If needed, the scanned image is rotated and saved again before showing the result page.

Why this is used:

- Canny edge detection and perspective correction fix the page boundary, but they do not know which side of the document is the top.
- PaddleOCR can detect text even when the image is sideways, but reading order may become reversed.
- Combining OpenCV rotation with PaddleOCR confidence and bounding-box analysis gives a simple, explainable solution.

File used:

```text
services/ocr_service.py
```

## AI Summarization

AI summarization is implemented in `services/ai_summary.py`.

Supported providers:

```text
Groq
OpenAI
```

Why an AI API is used:

- OCR extracts raw text, but raw text can be long.
- AI summarization converts the text into useful short points.
- This makes the app more helpful for notes, bills, letters, forms, and study material.

Prompt design:

The app asks the AI to produce:

- A short summary
- Five or fewer key points
- A concise student-friendly explanation

Why this prompt is useful:

- It keeps the summary structured.
- It avoids unnecessary long answers.
- It is suitable for college project demonstration.

API safety and error handling:

- API key is loaded from `.env`
- Provider can be switched using `AI_PROVIDER`
- Timeout is used to avoid hanging requests
- If the AI API fails, OCR results are still shown

## Security Measures

- `secure_filename` protects uploaded file names.
- Only image extensions are allowed: `png`, `jpg`, `jpeg`, `webp`.
- Maximum upload size is controlled using `MAX_UPLOAD_MB`.
- API keys are stored in `.env`, not hardcoded.
- Uploaded and processed files are stored in local folders.
- Download routes use Flask `send_from_directory`.

## Environment Variables

Create `.env` from `.env.example`.

```env
FLASK_DEBUG=0
MAX_UPLOAD_MB=10
PORT=5000

AI_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant

OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
```

Use Groq:

```env
AI_PROVIDER=groq
GROQ_API_KEY=your_key_here
```

Use OpenAI:

```env
AI_PROVIDER=openai
OPENAI_API_KEY=your_key_here
```

## Setup on Windows

Recommended one-command setup:

```powershell
.\setup_and_run.ps1
```

This script:

- Creates a virtual environment if missing
- Installs all dependencies
- Copies `.env.example` to `.env` if needed
- Starts the Flask app

Manual setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Fix for PaddleOCR Not Installed Error

If you see:

```text
PaddleOCR is not installed
```

It means Flask is running with a Python environment where PaddleOCR was not installed.

Fix:

```powershell
cd "C:\Users\hp\OneDrive\Documents\New project\ai-smart-document-scanner"
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Or simply run:

```powershell
.\setup_and_run.ps1
```

Do not run the app using a different Python interpreter after installing dependencies in `.venv`.

## Notes About PaddleOCR Terminal Logs

During the first OCR run, PaddleOCR may print messages like:

```text
Creating model
Model files already exist
No ccache found
oneDNN
```

These are startup/model-loading logs, not application errors. The important result is whether the upload reaches the result page and shows extracted text.

The app suppresses most PaddleOCR startup logs in code. The first upload can still be slower because PaddleOCR has to load its detection and recognition models into memory. After the first upload, later uploads are faster because the OCR engine is cached.

If you changed code while Flask was already running, stop the server with `CTRL+C` and start it again:

```powershell
python app.py
```

Keep `FLASK_DEBUG=0` while testing OCR uploads. Flask's debug reloader watches imported Python files, and PaddleOCR imports many large packages during the first upload. If the reloader is active, Flask can restart during `/upload` and the browser may show `ERR_CONNECTION_RESET`.

## Docker

Build:

```bash
docker build -t ai-smart-document-scanner .
```

Run:

```bash
docker run -p 5000:5000 --env-file .env ai-smart-document-scanner
```

## Railway Deployment

1. Push this project to GitHub.
2. Create a new Railway project from the repository.
3. Add environment variables from `.env.example`.
4. Railway uses the Dockerfile and `$PORT`.

## Viva Explanation

This project combines Flask, OpenCV, PaddleOCR, and AI summarization.

Flask manages the web app. OpenCV detects and scans the document. PaddleOCR reads text from the scanned image. Groq or OpenAI summarizes the extracted text. Bootstrap and JavaScript provide a clean frontend with upload and camera capture. Docker makes the app deployable.

The most important computer vision concept is converting a camera image into a scanned document using edge detection, contour detection, four-corner detection, and perspective transformation.
