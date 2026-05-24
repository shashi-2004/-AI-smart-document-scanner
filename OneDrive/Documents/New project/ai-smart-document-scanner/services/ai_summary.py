from __future__ import annotations

import os
from typing import Optional

import requests


class AISummaryError(Exception):
    """Raised when AI summarization fails."""


def build_prompt(text: str) -> str:
    return f"""
You are an OCR document assistant. Read the extracted document text and produce:
1. A short summary in simple language.
2. Five or fewer key points.
3. A concise explanation suitable for a student presentation.

Keep the answer clear and avoid adding facts that are not in the document.

Document text:
\"\"\"{text[:7000]}\"\"\"
""".strip()


def summarize_text(text: str) -> str:
    if not text.strip():
        raise AISummaryError("Cannot summarize empty OCR text.")

    provider = os.getenv("AI_PROVIDER", "groq").lower().strip()
    if provider == "openai":
        return summarize_with_openai(text)
    if provider == "groq":
        return summarize_with_groq(text)

    raise AISummaryError("Invalid AI_PROVIDER. Use 'groq' or 'openai' in .env.")


def summarize_with_groq(text: str) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    if not api_key:
        raise AISummaryError("Groq API key is missing. Add GROQ_API_KEY to your .env file.")

    return call_chat_api(
        url="https://api.groq.com/openai/v1/chat/completions",
        api_key=api_key,
        model=model,
        text=text,
    )


def summarize_with_openai(text: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        raise AISummaryError("OpenAI API key is missing. Add OPENAI_API_KEY to your .env file.")

    return call_chat_api(
        url="https://api.openai.com/v1/chat/completions",
        api_key=api_key,
        model=model,
        text=text,
    )


def call_chat_api(url: str, api_key: str, model: str, text: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You summarize OCR text accurately for students and keep the output concise.",
            },
            {"role": "user", "content": build_prompt(text)},
        ],
        "temperature": 0.2,
        "max_tokens": 500,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=25)
        response.raise_for_status()
    except requests.Timeout as exc:
        raise AISummaryError("AI API timed out. Please try again.") from exc
    except requests.RequestException as exc:
        message = extract_error_message(exc.response) if getattr(exc, "response", None) else str(exc)
        raise AISummaryError(f"AI API request failed: {message}") from exc

    data = response.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise AISummaryError("AI API returned an unexpected response.") from exc


def extract_error_message(response: Optional[requests.Response]) -> str:
    if response is None:
        return "No response received."
    try:
        data = response.json()
        return data.get("error", {}).get("message") or response.text[:300]
    except ValueError:
        return response.text[:300]
