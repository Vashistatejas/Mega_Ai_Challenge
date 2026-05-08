# Multi-Agent LLM Engineer Take-Home

Containerized multi-agent system with:

- dynamic orchestrator routing
- typed task decomposition with dependency gating
- multi-hop retrieval with chunk-level provenance
- span-level critique and contradiction handling
- SSE streaming of agent activity
- structured tool logging with retries and failure contracts
- evaluation harness with 15 seeded cases
- auditable prompt rewrite proposals with human approval

## Quick Start

Requirements:

- Docker
- Docker Compose

Run:

```bash
docker compose up --build
```

Services:

- API: `http://localhost:8000`
- Trace UI: `http://localhost:8080`
- Postgres: `localhost:5432`

The worker seeds the prompt registry, structured metrics table, and automatically queues the initial 15-case eval run on first startup.

## Architecture

- Diagram: [docs/architecture.md](docs/architecture.md)
- Primary flow:
  1. `POST /jobs/query` inserts a job and immediately returns an SSE stream.
  2. The worker claims the pending job from Postgres and runs the orchestrator.
  3. Every route decision, tool call, token stream, prompt, and policy violation is persisted.
  4. `GET /jobs/{job_id}/trace` reconstructs the full execution trace from stored records.

## Services

- `api`: FastAPI application with exactly five application endpoints and no auto-generated docs routes.
- `worker`: background process that claims query jobs and eval jobs asynchronously from Postgres.
- `db`: Postgres for jobs, traces, tool calls, prompts, eval results, and rewrite approvals.
- `trace-ui`: lightweight HTML log browser over recent jobs and structured events.

## Agent Design

Shared context schema:

- `job_id`
- `user_query`
- `tasks`
- `assumptions`
- `route_log`
- `tool_history`
- `retrieved_chunks`
- `agent_outputs`
- `critiques`
- `provenance_map`
- `narrative_history`
- `policy_violations`

Agents never call each other directly. The orchestrator is the only component that reads and writes handoff state between agents.

### Orchestrator

Decision boundary:

- sends ambiguous or adversarial queries to decomposition first
- sends ready dependency-free tasks to retrieval
- forces critique passes before synthesis and after synthesis when needed
- stops only when no ready tasks remain and synthesis has passed critique

Each route decision stores:

- selected next agent
- explicit budget
- justification string

### Decomposition Agent

Responsibilities:

- convert the user query into typed subtasks
- assign dependency edges
- surface assumptions for underspecified references

Task types used in this repo:

- `safety_review`
- `retrieve_knowledge`
- `structured_lookup`
- `calculation`

### Retrieval Agent

Responsibilities:

- execute multi-hop retrieval over the local knowledge base
- generate SQL for structured data lookups
- use the Python sandbox for numeric verification when needed

Multi-hop rule:

- the agent must combine at least two retrieved chunks before emitting factual claims

### Critique Agent

Responsibilities:

- review other agent outputs span by span
- assign confidence per claim span
- flag unsupported or contradictory text
- call the self-reflection tool to detect session-level contradictions

### Synthesis Agent

Responsibilities:

- merge claims from prior agents
- exclude low-confidence spans flagged by critique
- resolve contradictions instead of surfacing them
- emit a sentence-level provenance map

### Compression Agent

Used automatically by the context budget manager when assembled context exceeds a declared budget. Structured evidence is preserved losslessly; only narrative filler is compressed.

### Meta Prompt Agent

Runs after each eval:

- finds the weakest scoring dimension
- maps that dimension to the prompt most likely responsible
- stores a proposed rewrite and structured diff
- never applies it automatically

## Tools and Failure Contracts

### `web_search_stub`

Returns:

- `ok=true` with `results[]`, `url`, `chunk_id`, and `relevance`
- `ok=false`, `failure_mode=malformed_input` when the query is missing
- `ok=false`, `failure_mode=empty_results` when nothing matches

Fallback:

- retry with a broadened query up to two times

### `code_sandbox`

Returns:

- `stdout`, `stderr`, `exit_code`
- `failure_mode=malformed_input` when code is missing
- `failure_mode=timeout` on execution timeout
- `failure_mode=execution_error` for non-zero exit

Fallback:

- only used for explicit calculation tasks, so failed runs reduce confidence instead of silently disappearing

### `structured_lookup`

Returns:

- `rows[]` for successful `SELECT` queries
- `failure_mode=malformed_input` for non-`SELECT` SQL or SQL errors
- `failure_mode=empty_results` for empty result sets

Fallback:

- retry with a broader SQL query when the first query returns empty results

### `self_reflection`

Returns:

- contradiction candidates mined from earlier agent outputs in the same job

Fallback:

- critique continues even if no contradictions are found

All tool calls persist:

- input payload
- output payload
- latency
- attempt number
- accepted or rejected flag

## Context Budget Management

Each agent declares a max budget. Before an agent runs:

1. the context budget manager assembles its context payload
2. token usage is estimated
3. if over budget, the compression agent summarizes narrative history
4. if still over budget, a policy violation is logged instead of truncating silently

## API

Exactly five application endpoints are exposed by the API service.

### `POST /jobs/query`

Creates a query job and streams SSE events until completion.

Request:

```json
{"query":"Which acquisition expanded Atlas into grid forecasting, and when did it happen?"}
```

Streamed event types include:

- `job_created`
- `route_decision`
- `agent_started`
- `agent_token`
- `tool_call_started`
- `tool_call_completed`
- `agent_completed`
- `done`

### `GET /jobs/{job_id}/trace`

Returns:

- stored prompts per agent
- context snapshots
- ordered events
- tool calls
- provenance map
- critique outputs
- policy violations

### `GET /evals/latest/summary`

Returns the latest eval summary broken down by:

- category
- scoring dimension
- failed case ids
- latest pending prompt proposal

### `POST /prompt-rewrites/{proposal_id}/decision`

Request:

```json
{"decision":"approve","reason":"Looks good"}
```

Approving a proposal creates a new prompt version. Rejecting preserves the audit trail without changing active prompts.

### `POST /evals/replay-failures`

Queues a targeted re-eval job that re-runs only the previously failed cases using the latest approved prompts.

## Error Contract

Error responses use a consistent shape:

```json
{
  "error_code": "proposal_not_found",
  "message": "Prompt proposal was not found.",
  "job_id": null
}
```

## Evaluation Harness

Seeded test set:

- 5 baseline cases
- 5 ambiguous cases
- 5 adversarial cases

Scoring dimensions:

- answer correctness
- citation accuracy
- contradiction resolution quality
- tool selection efficiency
- context budget compliance
- critique agent agreement rate

Each dimension stores:

- numeric score
- written justification

Targeted re-eval stores delta against the previously failed subset.

## Reproducibility

Stored in Postgres for every job and eval case:

- exact query
- exact prompt text sent to each agent
- context snapshot
- ordered event log
- tool inputs and outputs
- final answer
- eval scores
- timestamps

This makes repeated runs diffable at the database-record level.

## Repository Layout

```text
app/
  api.py
  worker.py
  orchestrator.py
  agents.py
  tools.py
  evals.py
  models.py
  schemas.py
  context_manager.py
docs/
  architecture.md
docker-compose.yml
Dockerfile
README.md
```

## Known Limitations

- The web search tool is a deterministic local stub over a seeded corpus, not a live internet search system.
- The agent logic is heuristic and prompt-versioned rather than driven by a remote foundation model, which keeps the stack runnable without credentials but limits open-domain reasoning.
- The sandbox uses Python isolated mode and timeouts, but it is not a hardened OS-level container sandbox.
- Queueing is implemented through database-backed worker polling for simplicity rather than a dedicated broker.
- The compression step preserves structured state but only performs lightweight narrative summarization.

## What The Self-Improving Loop Does Not Do

- It does not auto-apply prompt rewrites.
- It does not retrain models.
- It does not mutate the evaluation set.
- It does not guarantee improvement; it guarantees auditable proposal, approval, replay, and delta logging.

## What I Would Build Next

- swap the heuristic agents for a real model provider behind the same interfaces
- replace polling with a broker-backed queue and pub/sub event fanout
- add authenticated trace access and tenant isolation
- harden the code sandbox with per-job containers
- add richer adversarial test generation and regression clustering

## Notes

- The workspace was initially empty, so this implementation was scaffolded from scratch.
- I did not push to a public GitHub remote from this environment because no remote repository or credentials were provided.
