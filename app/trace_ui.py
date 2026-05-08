from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from sqlalchemy import desc, select

from app.bootstrap import init_db
from app.config import get_settings
from app.db import session_scope
from app.models import Event, Job


settings = get_settings()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, title="trace-ui")


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/", response_class=HTMLResponse)
async def index():
    with session_scope() as session:
        jobs = session.scalars(select(Job).order_by(desc(Job.created_at)).limit(20)).all()
        events = session.scalars(select(Event).order_by(desc(Event.id)).limit(settings.trace_ui_page_size)).all()
    job_rows = "".join(
        f"<tr><td>{job.id}</td><td>{job.kind}</td><td>{job.status}</td><td>{job.query}</td></tr>" for job in jobs
    )
    event_rows = "".join(
        f"<tr><td>{event.timestamp.isoformat()}</td><td>{event.job_id}</td><td>{event.agent_id or ''}</td><td>{event.event_type}</td><td><pre>{event.payload}</pre></td></tr>"
        for event in events
    )
    return HTMLResponse(
        f"""
        <html>
          <head>
            <title>Trace UI</title>
            <style>
              body {{ font-family: 'Segoe UI', sans-serif; margin: 24px; background: #f6f3ea; color: #1f2937; }}
              table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; background: white; }}
              th, td {{ border: 1px solid #d1d5db; padding: 8px; vertical-align: top; text-align: left; }}
              h1 {{ margin-bottom: 8px; }}
              pre {{ white-space: pre-wrap; margin: 0; }}
            </style>
          </head>
          <body>
            <h1>Structured Trace Browser</h1>
            <p>Recent jobs and raw structured events from Postgres.</p>
            <h2>Jobs</h2>
            <table>
              <tr><th>Job ID</th><th>Kind</th><th>Status</th><th>Query</th></tr>
              {job_rows}
            </table>
            <h2>Recent Events</h2>
            <table>
              <tr><th>Timestamp</th><th>Job ID</th><th>Agent</th><th>Event</th><th>Payload</th></tr>
              {event_rows}
            </table>
          </body>
        </html>
        """
    )
