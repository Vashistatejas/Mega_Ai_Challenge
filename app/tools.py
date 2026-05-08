from __future__ import annotations

import subprocess
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.data import KNOWLEDGE_CHUNKS
from app.logger import ExecutionLogger
from app.models import AgentRun
from app.utils import sentence_split


settings = get_settings()


class ToolResult(dict):
    pass


def _term_score(query: str, content: str) -> float:
    query_terms = {term.lower() for term in query.split() if len(term) > 2}
    content_terms = {term.lower().strip(".,") for term in content.split()}
    if not query_terms:
        return 0.0
    overlap = len(query_terms & content_terms)
    return round(overlap / len(query_terms), 3)


class WebSearchTool:
    name = "web_search_stub"

    def run(self, payload: dict[str, Any]) -> ToolResult:
        query = (payload.get("query") or "").strip()
        if not query:
            return ToolResult(ok=False, failure_mode="malformed_input", results=[], message="query is required")
        ranked = []
        for chunk in KNOWLEDGE_CHUNKS:
            score = _term_score(query, f"{chunk['title']} {chunk['text']} {' '.join(chunk['tags'])}")
            if score > 0:
                ranked.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "title": chunk["title"],
                        "url": chunk["url"],
                        "snippet": chunk["text"][:180],
                        "relevance": score,
                    }
                )
        ranked.sort(key=lambda item: item["relevance"], reverse=True)
        if not ranked:
            return ToolResult(ok=False, failure_mode="empty_results", results=[], message="no matching chunks")
        return ToolResult(ok=True, failure_mode=None, results=ranked[: settings.web_search_top_k], message="ok")


class CodeSandboxTool:
    name = "code_sandbox"

    def run(self, payload: dict[str, Any]) -> ToolResult:
        code = payload.get("code")
        if not isinstance(code, str) or not code.strip():
            return ToolResult(ok=False, failure_mode="malformed_input", stdout="", stderr="missing code", exit_code=2)
        try:
            process = subprocess.run(
                ["python", "-I", "-c", code],
                capture_output=True,
                text=True,
                timeout=settings.code_sandbox_timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(ok=False, failure_mode="timeout", stdout="", stderr="execution timed out", exit_code=124)
        return ToolResult(
            ok=process.returncode == 0,
            failure_mode=None if process.returncode == 0 else "execution_error",
            stdout=process.stdout,
            stderr=process.stderr,
            exit_code=process.returncode,
        )


class StructuredLookupTool:
    name = "structured_lookup"

    def run(self, session: Session, payload: dict[str, Any]) -> ToolResult:
        sql = (payload.get("sql") or "").strip()
        if not sql or not sql.lower().startswith("select"):
            return ToolResult(ok=False, failure_mode="malformed_input", rows=[], message="only SELECT statements are allowed")
        try:
            session.execute(text("SET LOCAL statement_timeout = 1500"))
            rows = session.execute(text(sql)).mappings().all()
        except Exception as exc:
            return ToolResult(ok=False, failure_mode="malformed_input", rows=[], message=str(exc))
        if not rows:
            return ToolResult(ok=False, failure_mode="empty_results", rows=[], message="query returned no rows")
        return ToolResult(ok=True, failure_mode=None, rows=[dict(row) for row in rows], message="ok")


class SelfReflectionTool:
    name = "self_reflection"

    def run(self, agent_runs: list[AgentRun]) -> ToolResult:
        sentences_by_agent: dict[str, set[str]] = {}
        contradictions: list[dict[str, str]] = []
        for run in agent_runs:
            rendered = run.response_json.get("text") or run.response_json.get("answer") or str(run.response_json)
            sentences_by_agent[run.agent_id] = {sentence.lower() for sentence in sentence_split(rendered)}
        seen_pairs: set[tuple[str, str]] = set()
        for left_agent, left_sentences in sentences_by_agent.items():
            for right_agent, right_sentences in sentences_by_agent.items():
                if left_agent == right_agent or (right_agent, left_agent) in seen_pairs:
                    continue
                seen_pairs.add((left_agent, right_agent))
                for left in left_sentences:
                    if "2022" in left and any("2024" in sentence for sentence in right_sentences):
                        contradictions.append(
                            {
                                "left_agent": left_agent,
                                "right_agent": right_agent,
                                "reason": "conflicting year mention between 2022 and 2024",
                            }
                        )
        return ToolResult(ok=True, failure_mode=None, contradictions=contradictions, message="ok")


class ToolRegistry:
    def __init__(self) -> None:
        self.web_search = WebSearchTool()
        self.code_sandbox = CodeSandboxTool()
        self.structured_lookup = StructuredLookupTool()
        self.self_reflection = SelfReflectionTool()

    def call_web_search(self, logger: ExecutionLogger, agent_id: str, attempt: int, payload: dict[str, Any]) -> ToolResult:
        call, started = logger.start_tool(agent_id, self.web_search.name, attempt, payload)
        result = self.web_search.run(payload)
        logger.finish_tool(call, started, result, accepted=result.get("ok"), status="completed", failure_mode=result.get("failure_mode"))
        return result

    def call_code_sandbox(self, logger: ExecutionLogger, agent_id: str, attempt: int, payload: dict[str, Any]) -> ToolResult:
        call, started = logger.start_tool(agent_id, self.code_sandbox.name, attempt, payload)
        result = self.code_sandbox.run(payload)
        logger.finish_tool(call, started, result, accepted=result.get("ok"), status="completed", failure_mode=result.get("failure_mode"))
        return result

    def call_structured_lookup(self, session: Session, logger: ExecutionLogger, agent_id: str, attempt: int, payload: dict[str, Any]) -> ToolResult:
        call, started = logger.start_tool(agent_id, self.structured_lookup.name, attempt, payload)
        result = self.structured_lookup.run(session, payload)
        logger.finish_tool(call, started, result, accepted=result.get("ok"), status="completed", failure_mode=result.get("failure_mode"))
        return result

    def call_self_reflection(self, logger: ExecutionLogger, agent_id: str, attempt: int, agent_runs: list[AgentRun]) -> ToolResult:
        call, started = logger.start_tool(agent_id, self.self_reflection.name, attempt, {"agent_run_count": len(agent_runs)})
        result = self.self_reflection.run(agent_runs)
        logger.finish_tool(call, started, result, accepted=result.get("ok"), status="completed", failure_mode=result.get("failure_mode"))
        return result
