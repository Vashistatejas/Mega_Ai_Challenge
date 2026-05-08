from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Iterable


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def stable_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, default=str)


def sha256_text(value: object | None) -> str | None:
    if value is None:
        return None
    payload = value if isinstance(value, str) else stable_json(value)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def estimate_tokens(*parts: object) -> int:
    text = " ".join(stable_json(part) if not isinstance(part, str) else part for part in parts if part is not None)
    if not text:
        return 0
    return max(1, len(text.split()))


def sentence_split(text: str) -> list[str]:
    normalized = text.replace("?", ".").replace("!", ".")
    return [segment.strip() for segment in normalized.split(".") if segment.strip()]


def token_stream(text: str) -> Iterable[str]:
    for token in text.split():
        yield token + " "
