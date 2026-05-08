from __future__ import annotations

import json
import time
from collections.abc import Generator

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import desc, select

from app.bootstrap import init_db
from app.config import get_settings
from app.db import session_scope
from app.evals import decide_prompt_proposal, latest_eval_summary
from app.models import AgentRun, Event, Job, PromptProposal, ToolCall
from app.schemas import DecisionRequest, QueryRequest


settings = get_settings()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, title="multi-agent-takehome")


def _error(code: str, message: str, status_code: int, job_id: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error_code": code, "message": message, "job_id": job_id})


def _job_trace(session, job_id: str) -> dict:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"error_code": "job_not_found", "message": "Job was not found.", "job_id": job_id})
    events = session.scalars(select(Event).where(Event.job_id == job_id).order_by(Event.sequence)).all()
    agent_runs = session.scalars(select(AgentRun).where(AgentRun.job_id == job_id).order_by(AgentRun.id)).all()
    tool_calls = session.scalars(select(ToolCall).where(ToolCall.job_id == job_id).order_by(ToolCall.id)).all()
    synthesis_run = next((run for run in reversed(agent_runs) if run.agent_id == "synthesis_agent"), None)
    critique_run = next((run for run in reversed(agent_runs) if run.agent_id == "critique_agent"), None)
    return {
        "job_id": job.id,
        "kind": job.kind,
        "status": job.status,
        "query": job.query,
        "final_answer": job.final_answer,
        "error_code": job.error_code,
        "error_message": job.error_message,
        "events": [
            {
                "sequence": event.sequence,
                "timestamp": event.timestamp.isoformat(),
                "agent_id": event.agent_id,
                "event_type": event.event_type,
                "payload": event.payload,
                "input_hash": event.input_hash,
                "output_hash": event.output_hash,
                "latency_ms": event.latency_ms,
                "token_count": event.token_count,
                "policy_violations": event.policy_violations,
            }
            for event in events
        ],
        "agent_runs": [
            {
                "agent_id": run.agent_id,
                "prompt_name": run.prompt_name,
                "prompt_version": run.prompt_version,
                "prompt_text": run.prompt_text,
                "context_snapshot": run.context_snapshot,
                "response_json": run.response_json,
                "budget_max": run.budget_max,
                "budget_used": run.budget_used,
                "compressed": run.compressed,
                "status": run.status,
            }
            for run in agent_runs
        ],
        "tool_calls": [
            {
                "tool_name": call.tool_name,
                "agent_id": call.agent_id,
                "attempt": call.attempt,
                "input": call.input_payload,
                "output": call.output_payload,
                "accepted": call.accepted,
                "status": call.status,
                "failure_mode": call.failure_mode,
                "latency_ms": call.latency_ms,
            }
            for call in tool_calls
        ],
        "provenance_map": [] if synthesis_run is None else synthesis_run.response_json.get("provenance_map", []),
        "critiques": [] if critique_run is None else critique_run.response_json.get("critiques", []),
        "policy_violations": [violation for event in events for violation in event.policy_violations],
    }


def _sse(job_id: str) -> Generator[str, None, None]:
    cursor = 0
    yield f"event: job_created\ndata: {json.dumps({'job_id': job_id})}\n\n"
    while True:
        with session_scope() as session:
            job = session.get(Job, job_id)
            if job is None:
                yield f"event: error\ndata: {json.dumps({'error_code': 'job_not_found', 'message': 'Job disappeared.', 'job_id': job_id})}\n\n"
                return
            events = session.scalars(select(Event).where(Event.job_id == job_id, Event.sequence > cursor).order_by(Event.sequence)).all()
            for event in events:
                cursor = event.sequence
                payload = {
                    "job_id": job_id,
                    "sequence": event.sequence,
                    "timestamp": event.timestamp.isoformat(),
                    "agent_id": event.agent_id,
                    "event_type": event.event_type,
                    "payload": event.payload,
                    "policy_violations": event.policy_violations,
                }
                yield f"event: {event.event_type}\ndata: {json.dumps(payload)}\n\n"

            if job.status in {"completed", "failed"}:
                terminal = {"job_id": job_id, "status": job.status, "final_answer": job.final_answer, "error_code": job.error_code, "error_message": job.error_message}
                yield f"event: done\ndata: {json.dumps(terminal)}\n\n"
                return
        time.sleep(settings.sse_poll_interval_ms / 1000)


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.post("/jobs/query")
async def submit_query(request: QueryRequest):
    if not request.query.strip():
        return _error("invalid_query", "Query must not be empty.", 400)
    with session_scope() as session:
        job = Job(kind="query", query=request.query, status="pending")
        session.add(job)
        session.flush()
        job_id = job.id
    return StreamingResponse(_sse(job_id), media_type="text/event-stream")


@app.get("/jobs/{job_id}/trace")
async def get_trace(job_id: str):
    with session_scope() as session:
        try:
            return _job_trace(session, job_id)
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.detail)


@app.get("/evals/latest/summary")
async def get_latest_eval_summary():
    with session_scope() as session:
        return latest_eval_summary(session)


@app.post("/prompt-rewrites/{proposal_id}/decision")
async def decide_prompt_rewrite(proposal_id: int, request: DecisionRequest):
    with session_scope() as session:
        proposal = decide_prompt_proposal(session, proposal_id, request.decision, request.reason)
        if proposal is None:
            return _error("proposal_not_found", "Prompt proposal was not found.", 404)
        return {
            "proposal_id": proposal.id,
            "status": proposal.status,
            "prompt_name": proposal.prompt_name,
            "decision_reason": proposal.decision_reason,
        }


@app.post("/evals/replay-failures")
async def replay_failures():
    with session_scope() as session:
        pending = session.scalar(
            select(Job).where(Job.kind == "targeted_re_evaluation", Job.status.in_(["pending", "processing"])).order_by(desc(Job.created_at)).limit(1)
        )
        if pending is not None:
            return _error("eval_already_running", "A targeted re-evaluation job is already running.", 409, pending.id)
        job = Job(kind="targeted_re_evaluation", query="Replay previously failed eval cases with latest approved prompts.", status="pending")
        session.add(job)
        session.flush()
        return {"job_id": job.id, "status": job.status, "message": "Targeted re-evaluation queued."}
