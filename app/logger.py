from __future__ import annotations

import time
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import AgentRun, Event, ToolCall
from app.utils import estimate_tokens, sha256_text, utcnow


class ExecutionLogger:
    def __init__(self, session: Session, job_id: str):
        self.session = session
        self.job_id = job_id

    def _next_sequence(self) -> int:
        current = self.session.scalar(select(func.max(Event.sequence)).where(Event.job_id == self.job_id))
        return int(current or 0) + 1

    def event(
        self,
        event_type: str,
        *,
        agent_id: str | None = None,
        payload: dict[str, Any] | None = None,
        input_value: Any = None,
        output_value: Any = None,
        latency_ms: int | None = None,
        token_count: int | None = None,
        policy_violations: list[str] | None = None,
    ) -> None:
        self.session.add(
            Event(
                job_id=self.job_id,
                sequence=self._next_sequence(),
                agent_id=agent_id,
                event_type=event_type,
                payload=payload or {},
                input_hash=sha256_text(input_value),
                output_hash=sha256_text(output_value),
                latency_ms=latency_ms,
                token_count=token_count,
                policy_violations=policy_violations or [],
            )
        )
        self.session.flush()

    def start_agent(
        self,
        agent_id: str,
        prompt_name: str,
        prompt_version: int,
        prompt_text: str,
        context_snapshot: dict[str, Any],
        budget_max: int,
        compressed: bool,
    ) -> AgentRun:
        run = AgentRun(
            job_id=self.job_id,
            agent_id=agent_id,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
            prompt_text=prompt_text,
            context_snapshot=context_snapshot,
            budget_max=budget_max,
            compressed=compressed,
            status="started",
        )
        self.session.add(run)
        self.session.flush()
        self.event(
            "agent_started",
            agent_id=agent_id,
            payload={"budget_max": budget_max, "compressed": compressed},
            input_value=context_snapshot,
            token_count=estimate_tokens(context_snapshot),
        )
        return run

    def finish_agent(self, run: AgentRun, response_json: dict[str, Any], budget_used: int, status: str = "completed") -> None:
        run.response_json = response_json
        run.budget_used = budget_used
        run.status = status
        run.completed_at = utcnow()
        self.session.flush()
        self.event(
            "agent_completed",
            agent_id=run.agent_id,
            payload={"run_id": run.id, "status": status, "budget_used": budget_used},
            output_value=response_json,
            token_count=estimate_tokens(response_json),
        )

    def stream_text(self, agent_id: str, text: str) -> None:
        self.event(
            "agent_token",
            agent_id=agent_id,
            payload={"text": text},
            output_value=text,
            token_count=estimate_tokens(text),
        )

    def start_tool(self, agent_id: str, tool_name: str, attempt: int, input_payload: dict[str, Any]) -> tuple[ToolCall, float]:
        call = ToolCall(
            job_id=self.job_id,
            agent_id=agent_id,
            tool_name=tool_name,
            attempt=attempt,
            input_payload=input_payload,
            status="started",
        )
        self.session.add(call)
        self.session.flush()
        self.event("tool_call_started", agent_id=agent_id, payload={"tool_name": tool_name, "attempt": attempt, "input": input_payload})
        return call, time.perf_counter()

    def finish_tool(
        self,
        call: ToolCall,
        started_at: float,
        output_payload: dict[str, Any],
        *,
        accepted: bool | None,
        status: str,
        failure_mode: str | None,
    ) -> None:
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        call.output_payload = output_payload
        call.latency_ms = latency_ms
        call.accepted = accepted
        call.status = status
        call.failure_mode = failure_mode
        self.session.flush()
        self.event(
            "tool_call_completed",
            agent_id=call.agent_id,
            payload={
                "tool_name": call.tool_name,
                "attempt": call.attempt,
                "accepted": accepted,
                "status": status,
                "failure_mode": failure_mode,
            },
            input_value=call.input_payload,
            output_value=output_payload,
            latency_ms=latency_ms,
            token_count=estimate_tokens(output_payload),
        )

