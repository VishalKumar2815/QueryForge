"""HTTP layer for the side agent. Keeps agent logic out of the route handlers.

In main.py, the only line needed to expose it:
    from side_router import router as side_router
    app.include_router(side_router)
"""
import logging
import re

from fastapi import APIRouter, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
import context_manager as cm
from agents.side_agent import ask_side
from context_compress import LONG_INPUT, compress

logger = logging.getLogger("side")
router = APIRouter(prefix="/side", tags=["side agent"])
MAX_MESSAGE_CHARS = 100000      # long pastes are compressed before the agent sees them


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
    sid = _sid(session_id)
    try:
        summary = None
        if len(message) > LONG_INPUT:
            # from here on only the summary is used; the raw paste is not passed on
            message = summary = await run_in_threadpool(compress, message)
        result = await ask_side(sid, message, selected_context)
        if summary and isinstance(result, dict):
            result["compressed"] = summary      # the UI shares this, not the raw paste
        return result
    except Exception as e:  # noqa: BLE001
        logger.exception("Side agent route failed")
        raise HTTPException(500, f"Side agent failed: {e}")


@router.get("/handoffs")
def handoffs(session_id: str = "", status: str | None = None):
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


@router.post("/share")
def share(session_id: str = Form(""), summary: str = Form(""), pin: bool = Form(False)):
    """The user explicitly shares something with the main agent (the click is the approval)."""
    try:
        return cm.share_directly(_sid(session_id), summary, pin)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/context")
def context(session_id: str = ""):
    """Approved shared context (what the main agent may see)."""
    return cm.shared_context(_sid(session_id))


@router.get("/preview")
def preview(session_id: str = "", query: str = ""):
    """Exactly what the main agent would receive for this query right now. Read-only: for testing."""
    block = cm.main_context_block(_sid(session_id), query, mark=False)
    return {"block": block, "empty": not block}


@router.delete("/session")
def forget(session_id: str = ""):
    """Delete everything stored for this session (handoffs, shared context, side memory)."""
    cm.forget_session(_sid(session_id))
    return {"ok": True}