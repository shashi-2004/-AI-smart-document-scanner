$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment..."
    try {
        py -3.11 -m venv .venv
    }
    catch {
        python -m venv .venv
    }
}

Write-Host "Installing dependencies. PaddleOCR may take a few minutes..."
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example. Add your Groq or OpenAI API key for AI summaries."
}

Write-Host "Starting Flask app at http://127.0.0.1:5000"
.\.venv\Scripts\python.exe app.py
