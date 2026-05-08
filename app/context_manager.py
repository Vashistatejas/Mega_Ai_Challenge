from __future__ import annotations

from typing import Any

from app.schemas import SharedContext
from app.utils import estimate_tokens


class CompressionAgent:
    agent_id = "compression_agent"

    def compress(self, context: SharedContext) -> tuple[str, list[str]]:
        preserved = {
            "tasks": [task.model_dump() for task in context.tasks],
            "tool_history": context.tool_history,
            "retrieved_chunks": [chunk.model_dump() for chunk in context.retrieved_chunks],
            "critiques": [item.model_dump() for item in context.critiques],
            "provenance_map": [item.model_dump() for item in context.provenance_map],
        }
        summary = " | ".join(context.narrative_history[-3:])
        return summary, [f"preserved={list(preserved.keys())}", f"summary={summary}"]


class ContextBudgetManager:
    def __init__(self) -> None:
        self.compressor = CompressionAgent()

    def remaining_budget(self, max_budget: int, assembled_context: Any) -> int:
        return max_budget - estimate_tokens(assembled_context)

    def assemble(self, context: SharedContext, max_budget: int) -> tuple[dict[str, Any], bool, int, list[str]]:
        snapshot = {
            "user_query": context.user_query,
            "tasks": [task.model_dump() for task in context.tasks],
            "assumptions": context.assumptions,
            "retrieved_chunks": [chunk.model_dump() for chunk in context.retrieved_chunks],
            "agent_outputs": context.agent_outputs,
            "critiques": [item.model_dump() for item in context.critiques],
            "provenance_map": [item.model_dump() for item in context.provenance_map],
            "narrative_history": context.narrative_history,
            "tool_history": context.tool_history,
        }
        used = estimate_tokens(snapshot)
        if used <= max_budget:
            return snapshot, False, used, []

        compressed_summary, notes = self.compressor.compress(context)
        snapshot["narrative_history"] = [compressed_summary]
        used = estimate_tokens(snapshot)
        if used > max_budget:
            violations = [f"context_overflow:{used}>{max_budget}"]
            context.policy_violations.extend(violations)
            return snapshot, True, used, violations
        return snapshot, True, used, notes
