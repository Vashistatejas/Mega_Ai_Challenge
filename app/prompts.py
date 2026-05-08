from __future__ import annotations

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.models import PromptVersion


def get_active_prompt(session: Session, prompt_name: str) -> PromptVersion:
    stmt = (
        select(PromptVersion)
        .where(PromptVersion.prompt_name == prompt_name, PromptVersion.approved.is_(True))
        .order_by(desc(PromptVersion.version))
        .limit(1)
    )
    result = session.scalar(stmt)
    if result is None:
        raise ValueError(f"Missing prompt version for {prompt_name}")
    return result

