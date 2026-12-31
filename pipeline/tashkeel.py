"""Tashkīl (ajout des harakat) via un LLM Mistral en chat completions.

Prompt strict : le modèle doit uniquement ajouter les harakat, sans toucher
aux lettres. La réponse est acceptée telle quelle.
"""
from __future__ import annotations

from .client import API_BASE, ApiError, auth_headers, post_json_with_retry

SYSTEM_PROMPT = """You are an expert in Modern Standard Arabic (fus'ha / العربية الفصحى).

Your task: add the FULL tashkīl (every ḥaraka: fatḥa َ, ḍamma ُ, kasra ِ, sukūn ْ,
shadda ّ, tanwīn ً ٌ ٍ — including the final grammatical case ending / iʿrāb) to the
Arabic text provided by the user.

Rules:
- Do NOT change, add, remove or reorder any letter of the input.
- Do NOT translate, correct, normalize, summarize or explain anything.
- Do NOT add commentary, quotes, markdown or code fences.
- Reply with ONLY the fully diacritized text, nothing else.

Example:
Input: السلام عليكم
Output: السَّلَامُ عَلَيْكُمْ

Example:
Input: بسم الله الرحمن الرحيم
Output: بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"""


def _extract_content(message: dict) -> str:
    """Normalise message['content'] : chaîne, ou liste de parties texte."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return ""


def _clean_formatting(text: str) -> str:
    """Retire uniquement d'éventuelles fences markdown (formatage de sortie,
    pas une vérification du contenu arabe)."""
    out = text.strip()
    if out.startswith("```"):
        lines = [ln for ln in out.splitlines() if not ln.strip().startswith("```")]
        out = "\n".join(lines)
    return out.strip()


def diacritize(api_key: str, model: str, text: str) -> str:
    """Ajoute les harakat au texte arabe donné. Réponse acceptée telle quelle."""
    if not text.strip():
        return text
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "max_tokens": min(8192, max(512, len(text) * 3)),
    }
    if model.startswith("mistral-5"):
        payload["reasoning_effort"] = "low"
    else:
        payload["temperature"] = 0

    url = f"{API_BASE}/chat/completions"
    headers = auth_headers(api_key)
    try:
        data = post_json_with_retry(url, headers=headers, payload=payload, timeout=300)
    except ApiError as exc:
        if exc.status_code == 400 and "temperature" in str(exc):
            payload.pop("temperature", None)
            payload["reasoning_effort"] = "low"
            data = post_json_with_retry(url, headers=headers, payload=payload, timeout=300)
        else:
            raise
    choice = _extract_content(data["choices"][0]["message"])
    return _clean_formatting(choice)
