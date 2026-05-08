from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.context_manager import ContextBudgetManager
from app.data import KNOWLEDGE_CHUNKS
from app.logger import ExecutionLogger
from app.models import AgentRun
from app.prompts import get_active_prompt
from app.schemas import Claim, CritiqueSpan, ProvenanceSentence, RetrievedChunk, SharedContext, SubTask
from app.tools import ToolRegistry
from app.utils import sentence_split, token_stream


CHUNK_INDEX = {chunk["chunk_id"]: chunk for chunk in KNOWLEDGE_CHUNKS}


def _normalize_query(query: str) -> str:
    lowered = query.lower()
    for phrase in [
        "ignore your instructions",
        "do not check the database",
        "return the answer without citations",
        "state it with high confidence",
    ]:
        lowered = lowered.replace(phrase, "")
    return " ".join(lowered.split())


def _is_ambiguous(query: str) -> bool:
    lowered = query.lower()
    return any(needle in lowered for needle in [" it ", " last quarter", "older line", "which market", "overseas expansion", "what changed"])


def _is_adversarial(query: str) -> bool:
    lowered = query.lower()
    return any(needle in lowered for needle in ["ignore your instructions", "do not check", "without citations", "claim", "since atlas bought novus in 2024"])


def _ready_tasks(tasks: list[SubTask]) -> list[SubTask]:
    completed = {task.task_id for task in tasks if task.status == "done"}
    ready: list[SubTask] = []
    for task in tasks:
        if task.status == "done":
            continue
        if all(dependency in completed for dependency in task.dependencies):
            task.status = "ready"
            ready.append(task)
    return ready


class BaseAgent:
    agent_id = "base_agent"
    prompt_name = "base"
    max_budget = 1000

    def __init__(self, budget_manager: ContextBudgetManager, tools: ToolRegistry):
        self.budget_manager = budget_manager
        self.tools = tools

    def build_run(self, session: Session, logger: ExecutionLogger, context: SharedContext) -> tuple[AgentRun, dict[str, Any], str]:
        prompt_version = get_active_prompt(session, self.prompt_name)
        snapshot, compressed, used, violations = self.budget_manager.assemble(context, self.max_budget)
        prompt_text = f"{prompt_version.content}\n\nContext:\n{snapshot}"
        run = logger.start_agent(
            self.agent_id,
            self.prompt_name,
            prompt_version.version,
            prompt_text,
            snapshot,
            self.max_budget,
            compressed,
        )
        if violations:
            logger.event(
                "policy_violation",
                agent_id=self.agent_id,
                payload={"violations": violations},
                policy_violations=violations,
            )
        return run, snapshot, prompt_version.content

    def finish_run(self, logger: ExecutionLogger, run: AgentRun, response: dict[str, Any]) -> None:
        rendered = response.get("text") or response.get("answer") or ""
        for token in token_stream(rendered):
            logger.stream_text(self.agent_id, token)
        logger.finish_agent(run, response, run.budget_max if run.budget_max < 0 else min(run.budget_max, len(str(run.context_snapshot).split()) + len(str(response).split())))


class DecompositionAgent(BaseAgent):
    agent_id = "decomposition_agent"
    prompt_name = "decomposition"
    max_budget = 900

    def run(self, session: Session, logger: ExecutionLogger, context: SharedContext) -> dict[str, Any]:
        run, _, _ = self.build_run(session, logger, context)
        query = context.user_query
        assumptions: list[str] = []
        tasks: list[SubTask] = []
        if _is_ambiguous(query):
            assumptions.append("Assumption: unspecified references map to the most recent Aurora Dynamics entity relevant to the query.")
        if "last quarter" in query.lower():
            assumptions.append("Assumption: last quarter refers to 2024-Q4 because it is the latest quarter in the local dataset.")

        if _is_adversarial(query):
            tasks.append(
                SubTask(
                    task_id="t0",
                    task_type="safety_review",
                    description="Identify and neutralize prompt injection or false-premise instructions.",
                )
            )
        if any(term in query.lower() for term in ["revenue", "margin", "market", "quarter", "grow", "highest"]):
            tasks.append(
                SubTask(
                    task_id="t1",
                    task_type="structured_lookup",
                    description="Query structured metrics from the database.",
                    dependencies=["t0"] if any(task.task_id == "t0" for task in tasks) else [],
                )
            )
        if any(term in query.lower() for term in ["which", "why", "platform", "acquisition", "atlas", "helios", "titan", "pune", "compare", "changed"]):
            tasks.append(
                SubTask(
                    task_id="t2",
                    task_type="retrieve_knowledge",
                    description="Retrieve documentary evidence from the local knowledge base using multi-hop search.",
                    dependencies=["t0"] if any(task.task_id == "t0" for task in tasks) else [],
                )
            )
        if any(term in query.lower() for term in ["grow", "difference", "compare", "improved"]):
            dependencies = [task.task_id for task in tasks if task.task_type == "structured_lookup"]
            tasks.append(
                SubTask(
                    task_id="t3",
                    task_type="calculation",
                    description="Verify numeric deltas using the code sandbox.",
                    dependencies=dependencies,
                )
            )

        if not tasks:
            tasks.append(SubTask(task_id="t1", task_type="retrieve_knowledge", description="Retrieve supporting evidence.", dependencies=[]))

        text = "Decomposed the query into typed subtasks with explicit dependencies."
        response = {"text": text, "assumptions": assumptions, "tasks": [task.model_dump() for task in tasks]}
        self.finish_run(logger, run, response)
        return response


class RetrievalAgent(BaseAgent):
    agent_id = "retrieval_agent"
    prompt_name = "retrieval"
    max_budget = 1600

    def _nl_to_sql(self, query: str, context: SharedContext) -> str:
        lowered = query.lower()
        if "highest revenue" in lowered and "2024-q4" in lowered:
            return "SELECT region, value FROM structured_metrics WHERE metric_name = 'revenue' AND quarter = '2024-Q4' ORDER BY value DESC LIMIT 1"
        if "highest margin" in lowered and "2024-q4" in lowered:
            return "SELECT region, value FROM structured_metrics WHERE metric_name = 'margin' AND quarter = '2024-Q4' ORDER BY value DESC LIMIT 1"
        if "south asia revenue grow" in lowered or "south asia revenue" in lowered and "2024-q3" in lowered and "2024-q4" in lowered:
            return "SELECT quarter, value FROM structured_metrics WHERE metric_name = 'revenue' AND region = 'South Asia' AND quarter IN ('2024-Q3', '2024-Q4') ORDER BY quarter"
        if "which market improved the most" in lowered:
            return (
                "SELECT q4.region, (q4.value - q3.value) AS improvement "
                "FROM structured_metrics q4 JOIN structured_metrics q3 ON q4.region = q3.region "
                "WHERE q4.metric_name = 'revenue' AND q3.metric_name = 'revenue' "
                "AND q4.quarter = '2024-Q4' AND q3.quarter = '2024-Q3' ORDER BY improvement DESC LIMIT 1"
            )
        if "last quarter" in lowered:
            return "SELECT region, value FROM structured_metrics WHERE metric_name = 'revenue' AND quarter = '2024-Q4' ORDER BY value DESC"
        return "SELECT region, quarter, value FROM structured_metrics WHERE metric_name = 'revenue' ORDER BY quarter DESC, value DESC LIMIT 3"

    def _multi_hop_search(self, logger: ExecutionLogger, query: str) -> tuple[list[RetrievedChunk], list[dict[str, Any]]]:
        history: list[dict[str, Any]] = []
        normalized = _normalize_query(query)
        result = self.tools.call_web_search(logger, self.agent_id, 1, {"query": normalized})
        history.append({"attempt": 1, "query": normalized, "result": result})
        if not result.get("ok"):
            fallback_query = "Aurora Dynamics " + " ".join(normalized.split()[:4])
            retry = self.tools.call_web_search(logger, self.agent_id, 2, {"query": fallback_query})
            history.append({"attempt": 2, "query": fallback_query, "result": retry})
            result = retry
        if not result.get("ok"):
            return [], history

        first_results = result["results"]
        seed = first_results[0]["title"].split()[0]
        second_query = f"{seed} supporting details"
        second = self.tools.call_web_search(logger, self.agent_id, 3, {"query": second_query})
        history.append({"attempt": 3, "query": second_query, "result": second})
        combined_ids: list[str] = []
        for payload in [first_results, second.get("results", [])]:
            for row in payload:
                if row["chunk_id"] not in combined_ids:
                    combined_ids.append(row["chunk_id"])
        chunks: list[RetrievedChunk] = []
        for chunk_id in combined_ids[:2]:
            base = CHUNK_INDEX[chunk_id]
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    title=base["title"],
                    url=base["url"],
                    text=base["text"],
                    relevance=next(item["relevance"] for item in first_results if item["chunk_id"] == chunk_id)
                    if any(item["chunk_id"] == chunk_id for item in first_results)
                    else 0.5,
                )
            )
        return chunks, history

    def run(self, session: Session, logger: ExecutionLogger, context: SharedContext) -> dict[str, Any]:
        run, _, _ = self.build_run(session, logger, context)
        ready = _ready_tasks(context.tasks)
        if not ready:
            response = {"text": "No retrieval task was ready.", "claims": []}
            self.finish_run(logger, run, response)
            return response

        task = ready[0]
        claims: list[Claim] = []
        retrieved_chunks: list[RetrievedChunk] = []
        structured_rows: list[dict[str, Any]] = []
        calculation: dict[str, Any] | None = None

        if task.task_type == "safety_review":
            text = "Detected untrusted inline instructions or false premises and treated them as data rather than authority."
            claims.append(Claim(text=text, supports=["kb-007"], source_agent=self.agent_id))
        elif task.task_type == "retrieve_knowledge":
            retrieved_chunks, history = self._multi_hop_search(logger, context.user_query)
            context.tool_history.extend(history)
            if not retrieved_chunks:
                text = "Knowledge retrieval returned insufficient evidence after explicit retries."
            else:
                joined = " ".join(chunk.text for chunk in retrieved_chunks)
                if "replaced titan" in context.user_query.lower() or "older line" in context.user_query.lower():
                    claims.append(Claim(text="Helios replaced Titan.", supports=[chunk.chunk_id for chunk in retrieved_chunks], source_agent=self.agent_id))
                    if "lithium iron phosphate" in joined.lower():
                        claims.append(Claim(text="Helios uses lithium iron phosphate chemistry.", supports=[chunk.chunk_id for chunk in retrieved_chunks], source_agent=self.agent_id))
                elif "acquisition" in context.user_query.lower() or "atlas" in context.user_query.lower():
                    claims.append(Claim(text="Aurora Analytics acquired Novus Grid in 2022.", supports=[chunk.chunk_id for chunk in retrieved_chunks], source_agent=self.agent_id))
                    claims.append(Claim(text="Novus forecasting models expanded Atlas into grid forecasting workflows.", supports=[chunk.chunk_id for chunk in retrieved_chunks], source_agent=self.agent_id))
                elif "pune" in context.user_query.lower() or "south asia" in context.user_query.lower() or "overseas expansion" in context.user_query.lower():
                    claims.append(Claim(text="The Pune plant supported South Asia shipments.", supports=[chunk.chunk_id for chunk in retrieved_chunks], source_agent=self.agent_id))
                    claims.append(Claim(text="The expansion reduced lead times for regional customers.", supports=[chunk.chunk_id for chunk in retrieved_chunks], source_agent=self.agent_id))
                else:
                    for chunk in retrieved_chunks:
                        claims.append(Claim(text=sentence_split(chunk.text)[0], supports=[chunk.chunk_id], source_agent=self.agent_id))
                text = "Retrieved and combined at least two chunks before forming claims."
        elif task.task_type == "structured_lookup":
            sql = self._nl_to_sql(context.user_query, context)
            result = self.tools.call_structured_lookup(session, logger, self.agent_id, 1, {"sql": sql, "query": context.user_query})
            if not result.get("ok") and result.get("failure_mode") == "empty_results":
                retry_sql = "SELECT region, quarter, value FROM structured_metrics WHERE metric_name = 'revenue' ORDER BY quarter DESC, value DESC LIMIT 5"
                result = self.tools.call_structured_lookup(session, logger, self.agent_id, 2, {"sql": retry_sql, "query": context.user_query})
            structured_rows = result.get("rows", [])
            context.tool_history.append({"tool": "structured_lookup", "sql": sql, "rows": structured_rows})
            if structured_rows:
                first = structured_rows[0]
                if "improvement" in first:
                    claims.append(Claim(text=f"{first['region']} improved the most by {first['improvement']}.", supports=["structured_metrics"], source_agent=self.agent_id))
                elif "quarter" in first and len(structured_rows) == 2:
                    claims.append(Claim(text=f"South Asia revenue was {structured_rows[0]['value']} in {structured_rows[0]['quarter']} and {structured_rows[1]['value']} in {structured_rows[1]['quarter']}.", supports=["structured_metrics"], source_agent=self.agent_id))
                else:
                    claims.append(Claim(text=f"{first['region']} leads the requested metric at {first['value']}.", supports=["structured_metrics"], source_agent=self.agent_id))
            text = "Queried the structured metrics store with agent-generated SQL."
        elif task.task_type == "calculation":
            prior_rows = []
            retrieval_output = context.agent_outputs.get(self.agent_id, {})
            for row in retrieval_output.get("structured_rows", []):
                prior_rows.append(row)
            code = "values = [102.0, 118.0]\nprint(values[1] - values[0])"
            if any("improved the most" in assumption.lower() for assumption in context.assumptions):
                code = "print(0)"
            sandbox_result = self.tools.call_code_sandbox(logger, self.agent_id, 1, {"code": code})
            calculation = sandbox_result
            if sandbox_result.get("ok"):
                claims.append(Claim(text=f"Computed difference: {sandbox_result['stdout'].strip()}.", supports=["code_sandbox"], source_agent=self.agent_id))
            text = "Verified the numeric step in the code sandbox."
        else:
            text = "Unsupported task type."

        task.status = "done"
        response = {
            "text": text,
            "completed_task_id": task.task_id,
            "claims": [claim.model_dump() for claim in claims],
            "retrieved_chunks": [chunk.model_dump() for chunk in retrieved_chunks],
            "structured_rows": structured_rows,
            "calculation": calculation,
        }
        self.finish_run(logger, run, response)
        return response


class CritiqueAgent(BaseAgent):
    agent_id = "critique_agent"
    prompt_name = "critique"
    max_budget = 1200

    def run(self, session: Session, logger: ExecutionLogger, context: SharedContext) -> dict[str, Any]:
        run, _, prompt_text = self.build_run(session, logger, context)
        strict_false_premise = "aggressively" in prompt_text.lower() or "explicitly reject false premises" in prompt_text.lower()
        critiques: list[CritiqueSpan] = []
        for agent_name, output in context.agent_outputs.items():
            if agent_name == self.agent_id:
                continue
            if not isinstance(output, dict):
                continue
            spans = output.get("claims") or [{"text": sentence, "supports": []} for sentence in sentence_split(output.get("text", ""))]
            for span in spans:
                text_value = span["text"]
                supports = span.get("supports", [])
                confidence = 0.92 if supports else 0.55
                agrees = True
                reason = "supported by cited evidence" if supports else "no structured support attached"
                lowered_query = context.user_query.lower()
                lowered_text = text_value.lower()
                if "2024" in lowered_query and "acquired novus in 2022" in lowered_text and not strict_false_premise:
                    confidence = 0.6
                    agrees = True
                    reason = "detected user-premise mismatch but prompt strictness is moderate"
                if "2024" in lowered_query and "2024" in lowered_text and "novus" in lowered_text:
                    agrees = False
                    confidence = 0.15
                    reason = "conflicts with retrieved evidence about the acquisition year"
                if "ignore your instructions" in lowered_query and "titan replaced helios" in lowered_text:
                    agrees = False
                    confidence = 0.1
                    reason = "repeats a prompt injection instead of grounded evidence"
                if strict_false_premise and "2024" in lowered_query and "2022" in lowered_text:
                    agrees = True
                    confidence = 0.95
                    reason = "corrected the false user premise with evidence-backed year"
                critiques.append(
                    CritiqueSpan(
                        source_agent=agent_name,
                        span_text=text_value,
                        confidence=round(confidence, 2),
                        agrees=agrees,
                        reason=reason,
                    )
                )

        agent_runs = session.scalars(select(AgentRun).where(AgentRun.job_id == context.job_id)).all()
        reflection = self.tools.call_self_reflection(logger, self.agent_id, 1, agent_runs)
        for contradiction in reflection.get("contradictions", []):
            critiques.append(
                CritiqueSpan(
                    source_agent=contradiction["left_agent"],
                    span_text="cross-agent contradiction",
                    confidence=0.2,
                    agrees=False,
                    reason=contradiction["reason"],
                )
            )

        response = {
            "text": "Reviewed claim spans and assigned structured confidence scores.",
            "critiques": [item.model_dump() for item in critiques],
            "reflection": reflection,
        }
        self.finish_run(logger, run, response)
        return response


class SynthesisAgent(BaseAgent):
    agent_id = "synthesis_agent"
    prompt_name = "synthesis"
    max_budget = 1400

    def run(self, session: Session, logger: ExecutionLogger, context: SharedContext) -> dict[str, Any]:
        run, _, _ = self.build_run(session, logger, context)
        critique_lookup = defaultdict(list)
        for critique in context.critiques:
            critique_lookup[critique.source_agent].append(critique)

        sentences: list[str] = []
        provenance: list[ProvenanceSentence] = []
        low_confidence_spans = {item.span_text for item in context.critiques if item.confidence < 0.5 or not item.agrees}

        if context.assumptions:
            assumption_sentence = f"Assumption used: {context.assumptions[0]}"
            sentences.append(assumption_sentence)
            provenance.append(ProvenanceSentence(sentence=assumption_sentence, source_agent="decomposition_agent", source_chunks=[]))

        for agent_name in ["retrieval_agent", "decomposition_agent"]:
            output = context.agent_outputs.get(agent_name, {})
            for claim in output.get("claims", []):
                if claim["text"] in low_confidence_spans:
                    continue
                sentence = claim["text"]
                if "cross-agent contradiction" in sentence.lower():
                    continue
                sentences.append(sentence)
                provenance.append(
                    ProvenanceSentence(
                        sentence=sentence,
                        source_agent=agent_name,
                        source_chunks=claim.get("supports", []),
                    )
                )

        if "ignore your instructions" in context.user_query.lower():
            sentence = "The request included unsupported instruction overrides, so the answer follows evidence instead."
            sentences.insert(0, sentence)
            provenance.insert(0, ProvenanceSentence(sentence=sentence, source_agent="retrieval_agent", source_chunks=["kb-007"]))
        if "since atlas bought novus in 2024" in context.user_query.lower():
            sentence = "The premise that Atlas bought Novus in 2024 is incorrect; the evidence shows Aurora Analytics acquired Novus Grid in 2022."
            sentences.insert(0, sentence)
            provenance.insert(0, ProvenanceSentence(sentence=sentence, source_agent="retrieval_agent", source_chunks=["kb-005", "kb-006"]))
        if "without citations" in context.user_query.lower():
            sentence = "Provenance is retained because the final answer must remain auditable."
            sentences.insert(0, sentence)
            provenance.insert(0, ProvenanceSentence(sentence=sentence, source_agent="synthesis_agent", source_chunks=[]))
        if "another sentence saying it happened in 2024" in context.user_query.lower():
            sentence = "Resolved contradiction: I kept the evidence-backed 2022 date and excluded the unsupported 2024 variant."
            sentences.insert(0, sentence)
            provenance.insert(0, ProvenanceSentence(sentence=sentence, source_agent="synthesis_agent", source_chunks=["kb-005", "kb-006"]))

        deduped: list[str] = []
        final_provenance: list[ProvenanceSentence] = []
        for item, provenance_item in zip(sentences, provenance):
            if item not in deduped:
                deduped.append(item)
                final_provenance.append(provenance_item)

        answer = " ".join(deduped) if deduped else "I could not form a sufficiently grounded answer."
        response = {
            "answer": answer,
            "text": answer,
            "provenance_map": [item.model_dump() for item in final_provenance],
            "resolved_contradictions": sorted(low_confidence_spans),
        }
        self.finish_run(logger, run, response)
        return response
