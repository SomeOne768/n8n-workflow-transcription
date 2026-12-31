"""Client HTTP minimal pour l'API Mistral, avec retry + backoff exponentiel."""
from __future__ import annotations

import random
import time
from typing import Any

import requests

API_BASE = "https://api.eu.mistral.ai/v1"
MAX_RETRIES = 5


class ApiError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _backoff(attempt: int) -> float:
    return min(60.0, (2 ** attempt) + random.random())


def _handle_response(resp: requests.Response, url: str) -> Any:
    if resp.status_code >= 400:
        raise ApiError(
            f"HTTP {resp.status_code} sur {url} : {resp.text[:500]}",
            status_code=resp.status_code,
        )
    return resp.json()


def post_json_with_retry(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int = 300,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = ApiError(
                    f"HTTP {resp.status_code} sur {url} : {resp.text[:300]}"
                )
            else:
                return _handle_response(resp, url)
        except requests.RequestException as exc:
            last_error = exc
        if attempt < MAX_RETRIES - 1:
            time.sleep(_backoff(attempt))
    raise ApiError(f"Échec après {MAX_RETRIES} tentatives sur {url} : {last_error}")


def post_multipart_with_retry(
    url: str,
    headers: dict[str, str],
    data: dict[str, str],
    files: dict[str, Any],
    timeout: int = 900,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                url, headers=headers, data=data, files=files, timeout=timeout
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = ApiError(
                    f"HTTP {resp.status_code} sur {url} : {resp.text[:300]}"
                )
            else:
                return _handle_response(resp, url)
        except requests.RequestException as exc:
            last_error = exc
        if attempt < MAX_RETRIES - 1:
            time.sleep(_backoff(attempt))
    raise ApiError(f"Échec après {MAX_RETRIES} tentatives sur {url} : {last_error}")


def auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}
