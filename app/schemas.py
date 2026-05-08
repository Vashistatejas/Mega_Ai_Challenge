from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SubTask(BaseModel):
    task_id: str
    task_type: str
    description: str
    dependencies: list[str] = Field(default_factory=list)
    status: Literal["pending", "ready", "done"] = "pending"
    assumptions: list[str] = Field(default_factory=list)


class RouteDecision(BaseModel):
    next_agent: str
    justification: str
    budget: int


class RetrievedChunk(BaseModel):
    chunk_id: str
    title: str
    url: str
    text: str
    relevance: float


class Claim(BaseModel):
    text: str
    supports: list[str] = Field(default_factory=list)
    source_agent: str


class CritiqueSpan(BaseModel):
    source_agent: str
    span_text: str
    confidence: float
    agrees: bool
    reason: str


class ProvenanceSentence(BaseModel):
    sentence: str
    source_agent: str
    source_chunks: list[str] = Field(default_factory=list)


class SharedContext(BaseModel):
    job_id: str
    user_query: str
    tasks: list[SubTask] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    route_log: list[dict[str, Any]] = Field(default_factory=list)
    tool_history: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    agent_outputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    critiques: list[CritiqueSpan] = Field(default_factory=list)
    provenance_map: list[ProvenanceSentence] = Field(default_factory=list)
    narrative_history: list[str] = Field(default_factory=list)
    policy_violations: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    query: str


class DecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    reason: str = ""


class ApiError(BaseModel):
    error_code: str
    message: str
    job_id: str | None = None

