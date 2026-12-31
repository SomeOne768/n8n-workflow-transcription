"""Tashkīl (ajout des harakat) via un LLM Mistral en chat completions.

Prompt strict : le modèle doit uniquement ajouter les harakat, sans toucher
aux lettres. La réponse est acceptée telle quelle.
"""
from __future__ import annotations

from .client import API_BASE, auth_headers, post_json_with_retry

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
        "temperature": 0,
        "max_tokens": min(8192, max(512, len(text) * 3)),
    }
    data = post_json_with_retry(
        f"{API_BASE}/chat/completions",
        headers=auth_headers(api_key),
        payload=payload,
        timeout=300,
    )
    choice = data["choices"][0]["message"]["content"]
    return _clean_formatting(choice)
