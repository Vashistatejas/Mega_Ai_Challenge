from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.agents import CritiqueAgent, DecompositionAgent, RetrievalAgent, SynthesisAgent, _is_adversarial, _is_ambiguous, _ready_tasks
from app.context_manager import ContextBudgetManager
from app.logger import ExecutionLogger
from app.models import Job
from app.schemas import CritiqueSpan, ProvenanceSentence, RetrievedChunk, RouteDecision, SharedContext, SubTask
from app.tools import ToolRegistry


@dataclass
class OrchestratorServices:
    budget_manager: ContextBudgetManager
    tools: ToolRegistry


class Orchestrator:
    def __init__(self) -> None:
        services = OrchestratorServices(budget_manager=ContextBudgetManager(), tools=ToolRegistry())
        self.decomposition = DecompositionAgent(services.budget_manager, services.tools)
        self.retrieval = RetrievalAgent(services.budget_manager, services.tools)
        self.critique = CritiqueAgent(services.budget_manager, services.tools)
        self.synthesis = SynthesisAgent(services.budget_manager, services.tools)

    def _select_budget(self, agent_name: str, context: SharedContext) -> int:
        if agent_name == "retrieval_agent" and len(context.tasks) > 2:
            return 1800
        if agent_name == "critique_agent" and _is_adversarial(context.user_query):
            return 1400
        if agent_name == "decomposition_agent" and _is_ambiguous(context.user_query):
            return 1100
        return getattr(self, agent_name.split("_agent")[0], None).max_budget if hasattr(getattr(self, agent_name.split("_agent")[0], None), "max_budget") else 1200

    def _route(self, context: SharedContext) -> RouteDecision:
        if not context.agent_outputs.get("decomposition_agent") and (_is_ambiguous(context.user_query) or _is_adversarial(context.user_query)):
            return RouteDecision(next_agent="decomposition_agent", justification="The query is ambiguous or adversarial, so explicit task typing and dependency setup come first.", budget=1100)

        if not context.agent_outputs.get("decomposition_agent") and not context.tasks:
            synthetic_task = SubTask(task_id="auto-1", task_type="retrieve_knowledge", description="Direct retrieval for a straightforward question.")
            context.tasks = [synthetic_task]

        ready = _ready_tasks(context.tasks)
        if ready:
            return RouteDecision(next_agent="retrieval_agent", justification=f"{len(ready)} task(s) are ready and unresolved; evidence gathering should continue before synthesis.", budget=1800 if len(ready) > 1 else 1600)

        critique_output = context.agent_outputs.get("critique_agent")
        synthesis_output = context.agent_outputs.get("synthesis_agent")
        if not critique_output or (synthesis_output and critique_output.get("reviewed_synthesis") is False):
            return RouteDecision(next_agent="critique_agent", justification="A fresh span-level critique is needed before deciding whether the current evidence can be synthesized.", budget=1400 if _is_adversarial(context.user_query) else 1200)

        if not synthesis_output:
            return RouteDecision(next_agent="synthesis_agent", justification="All ready tasks are complete and critique feedback is available, so the system can synthesize a final answer.", budget=1400)

        disagreements = [item for item in context.critiques if not item.agrees and item.source_agent == "synthesis_agent"]
        if disagreements and context.agent_outputs.get("_synthesis_revisions", 0) < 1:
            return RouteDecision(next_agent="synthesis_agent", justification="The critique agent flagged synthesis spans, so one contradiction-resolution revision pass is warranted.", budget=1500)

        return RouteDecision(next_agent="finish", justification="No pending tasks remain and the final answer has completed critique.", budget=0)

    def run_job(self, session: Session, job: Job) -> SharedContext:
        logger = ExecutionLogger(session, job.id)
        context = SharedContext(job_id=job.id, user_query=job.query)
        logger.event("job_started", payload={"kind": job.kind, "query": job.query})

        while True:
            decision = self._route(context)
            context.route_log.append(decision.model_dump())
            logger.event("route_decision", payload=decision.model_dump())

            if decision.next_agent == "finish":
                break

            if decision.next_agent == "decomposition_agent":
                self.decomposition.max_budget = decision.budget
                output = self.decomposition.run(session, logger, context)
                context.tasks = [SubTask(**task) for task in output["tasks"]]
                context.assumptions.extend(output["assumptions"])
                context.agent_outputs["decomposition_agent"] = output
                context.narrative_history.append(output["text"])
            elif decision.next_agent == "retrieval_agent":
                self.retrieval.max_budget = decision.budget
                output = self.retrieval.run(session, logger, context)
                context.agent_outputs["retrieval_agent"] = {
                    "text": output["text"],
                    "claims": output["claims"],
                    "structured_rows": output["structured_rows"],
                    "calculation": output["calculation"],
                }
                for chunk in output["retrieved_chunks"]:
                    chunk_obj = RetrievedChunk(**chunk)
                    if all(existing.chunk_id != chunk_obj.chunk_id for existing in context.retrieved_chunks):
                        context.retrieved_chunks.append(chunk_obj)
                context.narrative_history.append(output["text"])
            elif decision.next_agent == "critique_agent":
                self.critique.max_budget = decision.budget
                output = self.critique.run(session, logger, context)
                context.critiques = [CritiqueSpan(**item) for item in output["critiques"]]
                output["reviewed_synthesis"] = "synthesis_agent" in context.agent_outputs
                context.agent_outputs["critique_agent"] = output
                context.narrative_history.append(output["text"])
            elif decision.next_agent == "synthesis_agent":
                self.synthesis.max_budget = decision.budget
                output = self.synthesis.run(session, logger, context)
                context.provenance_map = [item for item in context.provenance_map if False]
                context.provenance_map = [item if isinstance(item, ProvenanceSentence) else ProvenanceSentence(**item) for item in output["provenance_map"]]
                context.agent_outputs["synthesis_agent"] = output
                context.agent_outputs["_synthesis_revisions"] = context.agent_outputs.get("_synthesis_revisions", 0) + 1
                context.narrative_history.append(output["answer"])

        final = context.agent_outputs.get("synthesis_agent", {})
        job.final_answer = final.get("answer", "")
        job.status = "completed"
        logger.event("job_completed", payload={"final_answer": job.final_answer})
        return context
