"""Tashkīl (ajout des harakat) via mistral-5-flash (chat completions).

Le modèle répond parfois avec content=[{'type':'thinking',...}] SANS partie
'text' : on ne garde que les parties 'text' (jamais le thinking), on retry
en cas de réponse vide, et en dernier recours on retourne le texte brut —
aucune bulle ne doit jamais être perdue.
"""
from __future__ import annotations

import logging

from .client import API_BASE, ApiError, auth_headers, post_json_with_retry

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert in Modern Standard Arabic (fus'ha / العربية الفصحى).

Your task: add the FULL tashkīl (every ḥaraka: fatḥa َ, ḍamma ُ, kasra ِ, sukūn ْ,
shadda ّ, tanwīn ً ٌ ٍ — including the final grammatical case ending / iʿrāb) to the
Arabic text provided by the user.

IMPORTANT:
- Do NOT think, do NOT reason, do NOT add any commentary, explanation, blabla,
  markdown or code fences.
- Do NOT change, add, remove or reorder any letter of the input.
- Do NOT translate or summarize.
- Reply with ONLY the fully diacritized text — nothing else, no preamble, no quotes.

Example:
Input: السلام عليكم
Output: السَّلَامُ عَلَيْكُمْ

Example:
Input: بسم الله الرحمن الرحيم
Output: بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"""

MAX_ATTEMPTS = 5


def _extract_content(message: dict) -> str:
    """content peut être une chaîne ou une liste de parties ; on ne garde
    que les parties 'text' (jamais le 'thinking')."""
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
    """Retire uniquement d'éventuelles fences markdown (formatage de sortie)."""
    out = text.strip()
    if out.startswith("```"):
        lines = [ln for ln in out.splitlines() if not ln.strip().startswith("```")]
        out = "\n".join(lines)
    return out.strip()


def diacritize(api_key: str, model: str, text: str) -> str:
    """Ajoute les harakat au texte arabe.

    max_tokens couvre thinking + réponse : on prend une marge large, on double
    si finish_reason=length (réponse tronquée), on retry si la réponse est vide
    ou anormalement courte. Dernier recours : le texte brut (jamais de perte).
    """
    if not text.strip():
        return text
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    }
    # La famille Mistral 5 refuse "temperature" (contrôlée par reasoning_effort) :
    # on envoie reasoning_effort=low (le plus déterministe). Les autres modèles
    # reçoivent temperature=0. En cas de 400 sur temperature, on bascule.
    if model.startswith("mistral-5"):
        payload["reasoning_effort"] = "low"
    else:
        payload["temperature"] = 0

    url = f"{API_BASE}/chat/completions"
    headers = auth_headers(api_key)
    # Marge généreuse pour le bloc 'thinking' : le texte diacritisé fait ~1,5x
    # le brut en caractères, plus ~4096 tokens de marge pour le reasoning.
    max_tokens = min(32768, max(2048, len(text) * 4 + 4096))

    for attempt in range(1, MAX_ATTEMPTS + 1):
        payload["max_tokens"] = max_tokens
        try:
            data = post_json_with_retry(url, headers=headers, payload=payload, timeout=300)
        except ApiError as exc:
            if exc.status_code == 400 and "temperature" in str(exc):
                payload.pop("temperature", None)
                payload["reasoning_effort"] = "low"
                data = post_json_with_retry(url, headers=headers, payload=payload, timeout=300)
            else:
                raise
        choice = data["choices"][0]
        out = _clean_formatting(_extract_content(choice.get("message", {})))
        finish = choice.get("finish_reason")
        # Réponse complète si : texte présent, pas tronquée (finish_reason),
        # et longueur cohérente (>= 50 % du brut — un diacritisé complet fait ~140 %)
        if out and finish != "length" and len(out) >= 0.5 * len(text):
            return out
        if attempt < MAX_ATTEMPTS:
            if finish == "length":
                max_tokens = min(32768, max_tokens * 2)
                log.warning("tashkīl: finish_reason=length → max_tokens x2 = %d (essai %d/%d)",
                            max_tokens, attempt, MAX_ATTEMPTS)
            else:
                log.warning("tashkīl: réponse vide ou tronquée (essai %d/%d), retry...",
                            attempt, MAX_ATTEMPTS)
    log.warning("tashkīl: échec après %d essais → fallback sur le texte brut", MAX_ATTEMPTS)
    return text
