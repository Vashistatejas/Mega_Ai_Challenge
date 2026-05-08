# Architecture

```mermaid
flowchart LR
    Client -->|POST /jobs/query SSE| API
    API -->|insert job + poll events| DB[(Postgres)]
    Worker -->|claim pending job| DB
    Worker --> Orchestrator
    Orchestrator --> SharedContext
    SharedContext --> ContextBudgetManager
    Orchestrator --> DecompositionAgent
    Orchestrator --> RetrievalAgent
    Orchestrator --> CritiqueAgent
    Orchestrator --> SynthesisAgent
    ContextBudgetManager --> CompressionAgent
    RetrievalAgent --> WebSearchTool
    RetrievalAgent --> SQLLookupTool
    RetrievalAgent --> CodeSandboxTool
    CritiqueAgent --> SelfReflectionTool
    Orchestrator --> StructuredLogger
    StructuredLogger --> DB
    Worker --> EvalHarness
    EvalHarness --> MetaPromptAgent
    API -->|GET trace| DB
    TraceUI --> DB
```

## Services

- `api`: FastAPI server with exactly five application endpoints. The query endpoint returns SSE while a separate worker processes the job asynchronously.
- `worker`: background process that claims pending jobs from Postgres, runs the orchestrator, stores every prompt/tool/output, and executes eval runs.
- `db`: Postgres stores jobs, traces, tool calls, prompt versions, eval results, and prompt rewrite approvals.
- `trace-ui`: lightweight HTML log browser over recent structured events and job traces.

