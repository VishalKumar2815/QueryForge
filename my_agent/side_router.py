"""HTTP layer for the side agent. Keeps agent logic out of the route handlers.

In main.py, the only line needed to expose it:
    from agents.side_router import router as side_router
    app.include_router(side_router)
"""
import re

from fastapi import APIRouter, Form, HTTPException

import context_manager as cm
from agents.side_agent import ask_side

router = APIRouter(prefix="/side", tags=["side agent"])
MAX_MESSAGE_CHARS = 20000


def _sid(session_id: str) -> str:
    sid = re.sub(r"[^A-Za-z0-9_-]", "", session_id or "")[:64]
    if not sid:
        raise HTTPException(400, "session_id is required")
    return sid


@router.post("/ask")
async def ask(message: str = Form(""), session_id: str = Form(""), selected_context: str = Form("")):
    """Ask the side agent directly. No relay through the main agent."""
    if len(message) > MAX_MESSAGE_CHARS:
        raise HTTPException(413, f"Message is longer than {MAX_MESSAGE_CHARS} characters.")
    return await ask_side(_sid(session_id), message, selected_context)


@router.get("/handoffs")
def handoffs(session_id: str, status: str | None = None):
    return {"handoffs": cm.list_handoffs(_sid(session_id), status)}


@router.post("/handoffs/{handoff_id}/review")
def review(handoff_id: str, session_id: str = Form(""), action: str = Form(""),
           edited_summary: str = Form(""), expected_version: int | None = Form(None)):
    """User decision: approve, edit, pin or reject a proposed handoff."""
    try:
        return cm.review_handoff(_sid(session_id), handoff_id, action, edited_summary, expected_version)
    except KeyError:
        raise HTTPException(404, "Handoff not found")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@router.get("/context")
def context(session_id: str):
    """Approved shared context (what the main agent may see)."""
    return cm.shared_context(_sid(session_id))