from __future__ import annotations

from sqlalchemy import select

from app.data import DEFAULT_PROMPTS, STRUCTURED_METRICS
from app.db import Base, engine, session_scope
from app.models import PromptVersion, StructuredMetric


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    with session_scope() as session:
        prompt_exists = session.scalar(select(PromptVersion.id).limit(1))
        if prompt_exists is None:
            for prompt_name, content in DEFAULT_PROMPTS.items():
                session.add(
                    PromptVersion(
                        prompt_name=prompt_name,
                        version=1,
                        content=content,
                        approved=True,
                    )
                )

        metric_exists = session.scalar(select(StructuredMetric.id).limit(1))
        if metric_exists is None:
            for row in STRUCTURED_METRICS:
                session.add(StructuredMetric(**row))

