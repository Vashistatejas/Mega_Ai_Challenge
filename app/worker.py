from __future__ import annotations

import time

from sqlalchemy import desc, select

from app.bootstrap import init_db
from app.config import get_settings
from app.db import session_scope
from app.evals import run_eval
from app.models import EvalRun, Job
from app.orchestrator import Orchestrator


settings = get_settings()


def _ensure_initial_eval_job() -> None:
    with session_scope() as session:
        has_eval = session.scalar(select(EvalRun.id).limit(1))
        pending_eval = session.scalar(select(Job).where(Job.kind == "initial_eval", Job.status.in_(["pending", "processing"])).limit(1))
        if has_eval is None and pending_eval is None:
            session.add(Job(kind="initial_eval", query="Run the seeded 15-case evaluation harness.", status="pending"))


def _claim_next_job() -> str | None:
    with session_scope() as session:
        job = session.scalar(select(Job).where(Job.status == "pending").order_by(Job.created_at).limit(1))
        if job is None:
            return None
        job.status = "processing"
        session.flush()
        return job.id


def _process_job(job_id: str) -> None:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            return
        try:
            if job.kind in {"query", "eval_case"}:
                Orchestrator().run_job(session, job)
            elif job.kind == "initial_eval":
                run_eval(session, job, targeted_failed_only=False)
            elif job.kind == "targeted_re_evaluation":
                run_eval(session, job, targeted_failed_only=True)
            else:
                job.status = "failed"
                job.error_code = "unknown_job_kind"
                job.error_message = f"Unsupported job kind: {job.kind}"
        except Exception as exc:
            job.status = "failed"
            job.error_code = "job_execution_failed"
            job.error_message = str(exc)


def main() -> None:
    init_db()
    _ensure_initial_eval_job()
    while True:
        job_id = _claim_next_job()
        if job_id is None:
            time.sleep(settings.worker_poll_interval_ms / 1000)
            continue
        _process_job(job_id)


if __name__ == "__main__":
    main()

