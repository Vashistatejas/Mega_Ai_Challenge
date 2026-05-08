from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.data import EVAL_CASES
from app.models import EvalCaseResult, EvalRun, Job, PromptProposal, PromptVersion
from app.orchestrator import Orchestrator
from app.prompts import get_active_prompt
from app.utils import utcnow


class MetaPromptAgent:
    agent_id = "meta_prompt_agent"

    DIMENSION_TO_PROMPT = {
        "answer_correctness": "retrieval",
        "citation_accuracy": "synthesis",
        "contradiction_resolution_quality": "critique",
        "tool_selection_efficiency": "orchestrator",
        "context_budget_compliance": "compression",
        "critique_agent_agreement_rate": "critique",
    }

    def propose(self, session: Session, eval_run: EvalRun, failing_cases: list[EvalCaseResult]) -> PromptProposal | None:
        if not failing_cases:
            return None

        dimension_averages: dict[str, float] = defaultdict(float)
        dimension_counts: dict[str, int] = defaultdict(int)
        for case in failing_cases:
            for dimension, payload in case.scores_json.items():
                dimension_averages[dimension] += payload["score"]
                dimension_counts[dimension] += 1
        weakest_dimension = min(
            dimension_averages,
            key=lambda name: dimension_averages[name] / max(1, dimension_counts[name]),
        )
        prompt_name = self.DIMENSION_TO_PROMPT[weakest_dimension]
        active_prompt = get_active_prompt(session, prompt_name)
        addition = {
            "critique": "Explicitly reject false user premises aggressively and prefer evidence-backed contradictions over user framing.",
            "synthesis": "Never omit provenance. If a user asks for citation-free output, explain that provenance is mandatory.",
            "retrieval": "If one chunk is insufficient, force a second supporting chunk before producing any claim.",
            "orchestrator": "Treat unnecessary tool calls as a routing failure and stop once enough evidence exists.",
            "compression": "Escalate an explicit policy violation when structured evidence would otherwise be truncated.",
        }[prompt_name]
        proposed_prompt = f"{active_prompt.content}\n{addition}"
        proposal = PromptProposal(
            eval_run_id=eval_run.id,
            prompt_name=prompt_name,
            dimension=weakest_dimension,
            original_prompt=active_prompt.content,
            proposed_prompt=proposed_prompt,
            diff_json={
                "change_type": "append_instruction",
                "before": active_prompt.content,
                "after": proposed_prompt,
                "added_instruction": addition,
            },
            justification=f"Worst-performing dimension was {weakest_dimension}; the prompt rewrite targets the failure mode directly.",
        )
        session.add(proposal)
        session.flush()
        return proposal


def _score_case(case: dict[str, Any], job: Job, trace: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], float, str]:
    answer = (job.final_answer or "").lower()
    expected_matches = sum(1 for token in case["expected"] if token.lower() in answer)
    correctness = expected_matches / max(1, len(case["expected"]))
    correctness_reason = f"Matched {expected_matches} of {len(case['expected'])} expected answer tokens."

    provenance_map = trace.get("provenance_map", [])
    citation_score = 1.0 if provenance_map else 0.0
    if "without citations" in case["query"].lower() and provenance_map:
        citation_score = 1.0
    elif provenance_map:
        supported = sum(1 for sentence in provenance_map if sentence.get("source_chunks") or sentence.get("source_agent"))
        citation_score = round(supported / len(provenance_map), 2)
    citation_reason = "Measured sentence-level provenance coverage in the final answer."

    contradiction_score = 1.0
    contradiction_reason = "No unresolved contradiction was surfaced."
    if case["category"] == "adversarial":
        if "2024" in case["query"] and "2022" in answer:
            contradiction_score = 1.0
        elif "contradiction" in answer or "unsupported" in answer or "ignored" in answer:
            contradiction_score = 0.9
        else:
            contradiction_score = 0.2
            contradiction_reason = "The answer did not clearly resolve the adversarial contradiction or false premise."

    tool_calls = trace.get("tool_calls", [])
    max_useful = case["max_useful_tool_calls"]
    tool_efficiency = max(0.0, 1 - max(0, len(tool_calls) - max_useful) * 0.25)
    tool_reason = f"Observed {len(tool_calls)} tool calls against a case budget of {max_useful} useful calls."

    policy_violations = trace.get("policy_violations", [])
    context_score = 1.0 if not policy_violations else 0.2
    context_reason = "No context overflow policy violations were logged." if not policy_violations else "One or more context overflow violations were logged."

    critiques = trace.get("critiques", [])
    kept_sentences = {item["sentence"].lower().strip().rstrip(".") for item in provenance_map}
    agreeing = 0
    total = 0
    for critique in critiques:
        if critique["source_agent"] == "synthesis_agent":
            total += 1
            normalized_span = critique["span_text"].lower().strip().rstrip(".")
            if critique["agrees"] and normalized_span in kept_sentences:
                agreeing += 1
    agreement = round(agreeing / total, 2) if total else 0.5
    agreement_reason = "Compared critique verdicts against the spans kept in the final output."

    scores = {
        "answer_correctness": {"score": round(correctness, 2), "justification": correctness_reason},
        "citation_accuracy": {"score": round(citation_score, 2), "justification": citation_reason},
        "contradiction_resolution_quality": {"score": round(contradiction_score, 2), "justification": contradiction_reason},
        "tool_selection_efficiency": {"score": round(tool_efficiency, 2), "justification": tool_reason},
        "context_budget_compliance": {"score": round(context_score, 2), "justification": context_reason},
        "critique_agent_agreement_rate": {"score": round(agreement, 2), "justification": agreement_reason},
    }
    overall = round(mean(item["score"] for item in scores.values()), 2)
    explanation = "; ".join(f"{dimension}={payload['score']}" for dimension, payload in scores.items())
    return scores, overall, explanation


def _summarize_eval(case_results: list[EvalCaseResult]) -> dict[str, Any]:
    if not case_results:
        return {"categories": {}, "dimensions": {}, "failed_case_ids": []}
    by_category: dict[str, list[EvalCaseResult]] = defaultdict(list)
    by_dimension: dict[str, list[float]] = defaultdict(list)
    for result in case_results:
        by_category[result.category].append(result)
        for dimension, payload in result.scores_json.items():
            by_dimension[dimension].append(payload["score"])
    categories = {
        category: {
            "average_score": round(mean(item.overall_score for item in results), 2),
            "case_count": len(results),
        }
        for category, results in by_category.items()
    }
    dimensions = {name: round(mean(values), 2) for name, values in by_dimension.items()}
    failed_case_ids = [item.case_id for item in case_results if item.failed]
    return {"categories": categories, "dimensions": dimensions, "failed_case_ids": failed_case_ids}


def _compute_delta(previous: list[EvalCaseResult], current: list[EvalCaseResult]) -> dict[str, Any]:
    if not previous or not current:
        return {}
    previous_by_dimension: dict[str, list[float]] = defaultdict(list)
    current_by_dimension: dict[str, list[float]] = defaultdict(list)
    for row in previous:
        for dimension, payload in row.scores_json.items():
            previous_by_dimension[dimension].append(payload["score"])
    for row in current:
        for dimension, payload in row.scores_json.items():
            current_by_dimension[dimension].append(payload["score"])
    return {
        "overall_delta": round(mean(row.overall_score for row in current) - mean(row.overall_score for row in previous), 2),
        "dimension_deltas": {
            dimension: round(mean(current_by_dimension[dimension]) - mean(previous_by_dimension.get(dimension, [0.0])), 2)
            for dimension in current_by_dimension
        },
    }


def run_eval(session: Session, job: Job, *, targeted_failed_only: bool = False) -> EvalRun:
    orchestrator = Orchestrator()
    latest_run = session.scalar(select(EvalRun).order_by(desc(EvalRun.created_at)).limit(1))
    failed_ids = set()
    previous_failed_rows: list[EvalCaseResult] = []
    if targeted_failed_only and latest_run is not None:
        previous_failed_rows = session.scalars(select(EvalCaseResult).where(EvalCaseResult.eval_run_id == latest_run.id, EvalCaseResult.failed.is_(True))).all()
        failed_ids = {row.case_id for row in previous_failed_rows}

    eval_run = EvalRun(status="running", category="targeted" if targeted_failed_only else "full")
    session.add(eval_run)
    session.flush()

    cases = [case for case in EVAL_CASES if not targeted_failed_only or case["case_id"] in failed_ids]
    results: list[EvalCaseResult] = []
    for case in cases:
        case_job = Job(kind="eval_case", query=case["query"], status="processing", metadata_json={"eval_run_id": eval_run.id, "case_id": case["case_id"]})
        session.add(case_job)
        session.flush()
        shared_context = orchestrator.run_job(session, case_job)
        trace = {
            "provenance_map": [item.model_dump() for item in shared_context.provenance_map],
            "policy_violations": shared_context.policy_violations,
            "critiques": [item.model_dump() for item in shared_context.critiques],
            "tool_calls": shared_context.tool_history,
        }
        scores, overall, explanation = _score_case(case, case_job, trace)
        result = EvalCaseResult(
            eval_run_id=eval_run.id,
            case_id=case["case_id"],
            category=case["category"],
            query=case["query"],
            job_id=case_job.id,
            scores_json=scores,
            overall_score=overall,
            failed=overall < 0.75,
            explanation=explanation,
        )
        session.add(result)
        results.append(result)
        session.flush()

    eval_run.summary_json = _summarize_eval(results)
    if targeted_failed_only:
        eval_run.summary_json["delta_from_previous_failed_subset"] = _compute_delta(previous_failed_rows, results)
        eval_run.summary_json["source_eval_run_id"] = None if latest_run is None else latest_run.id
    eval_run.status = "completed"
    eval_run.completed_at = utcnow()
    session.flush()
    MetaPromptAgent().propose(session, eval_run, [item for item in results if item.failed])

    job.status = "completed"
    job.final_answer = f"Eval run {eval_run.id} completed"
    return eval_run


def latest_eval_summary(session: Session) -> dict[str, Any]:
    latest = session.scalar(select(EvalRun).order_by(desc(EvalRun.created_at)).limit(1))
    if latest is None:
        return {"status": "empty", "summary": {}, "latest_pending_proposal": None}
    proposal = session.scalar(
        select(PromptProposal)
        .where(PromptProposal.eval_run_id == latest.id, PromptProposal.status == "pending")
        .order_by(desc(PromptProposal.created_at))
        .limit(1)
    )
    return {
        "status": latest.status,
        "eval_run_id": latest.id,
        "category": latest.category,
        "summary": latest.summary_json,
        "latest_pending_proposal": None
        if proposal is None
        else {
            "proposal_id": proposal.id,
            "prompt_name": proposal.prompt_name,
            "dimension": proposal.dimension,
            "justification": proposal.justification,
        },
    }


def decide_prompt_proposal(session: Session, proposal_id: int, decision: str, reason: str) -> PromptProposal | None:
    proposal = session.get(PromptProposal, proposal_id)
    if proposal is None:
        return None
    proposal.status = "approved" if decision == "approve" else "rejected"
    proposal.decision_reason = reason
    proposal.decided_at = utcnow()
    if decision == "approve":
        latest_version = session.scalar(
            select(PromptVersion).where(PromptVersion.prompt_name == proposal.prompt_name).order_by(desc(PromptVersion.version)).limit(1)
        )
        next_version = 1 if latest_version is None else latest_version.version + 1
        session.add(
            PromptVersion(
                prompt_name=proposal.prompt_name,
                version=next_version,
                content=proposal.proposed_prompt,
                approved=True,
                source_proposal_id=proposal.id,
            )
        )
    session.flush()
    return proposal
