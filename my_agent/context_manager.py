"""Context Manager: the workbook's "Context Service" (MVP version, in memory).

It owns the shared task context. Agents never write to each other directly:
- The side agent PROPOSES a handoff (status "pending").
- The USER approves, edits, pins or rejects it.
- Only approved handoffs become shared context, and the main agent only ever sees
  a small, budgeted "context packet" built from approved items.
- Each agent keeps its own private memory in a separate namespace.

Everything goes through this module's functions, so you can later swap the in-memory
dicts for PostgreSQL without touching the agents.
"""
import re
import threading
import time
import uuid
from collections import defaultdict, deque

_lock = threading.Lock()
_shared: dict[str, dict] = {}                      # session_id -> {"version": int, "items": [handoff]}
_proposals: dict[str, dict] = defaultdict(dict)    # session_id -> {handoff_id: handoff}
_memory: dict[tuple, deque] = {}                   # (agent, session_id) -> recent entries

ACTIONS = {"approve", "reject", "pin", "edit"}


def _clip(text, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _state(session_id: str) -> dict:
    return _shared.setdefault(session_id, {"version": 0, "items": []})


def _words(text: str) -> set:
    return set(re.findall(r"\w{4,}", text.lower()))


# ------------------------------------------------------------------ handoffs
def propose_handoff(session_id, compact_summary, relevant_facts=None, decisions=None,
                    unresolved_items=None, source_refs=None) -> dict:
    """Side agent -> Context Manager. Stored as a PENDING proposal, never as shared context."""
    with _lock:
        h = {
            "handoff_id": uuid.uuid4().hex[:10],
            "task_id": session_id,
            "compact_summary": _clip(compact_summary, 600),
            "relevant_facts": [_clip(x, 200) for x in (relevant_facts or [])[:8]],
            "decisions": [_clip(x, 200) for x in (decisions or [])[:6]],
            "unresolved_items": [_clip(x, 200) for x in (unresolved_items or [])[:6]],
            "source_refs": [_clip(x, 120) for x in (source_refs or [])[:8]],
            "status": "pending",
            "pinned": False,
            "context_version": _state(session_id)["version"],
            "created_at": time.time(),
        }
        _proposals[session_id][h["handoff_id"]] = h
        return dict(h)


def review_handoff(session_id, handoff_id, action, edited_summary="", expected_version=None) -> dict:
    """User decision on a proposal. Raises ValueError (bad input), KeyError (unknown id),
    RuntimeError (stale version: someone changed the shared context first)."""
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {sorted(ACTIONS)}")
    with _lock:
        h = _proposals[session_id].get(handoff_id)
        if h is None:
            raise KeyError(handoff_id)
        st = _state(session_id)
        if expected_version is not None and expected_version != st["version"]:
            raise RuntimeError("Shared context changed. Reload and try again.")

        if action == "edit":
            if not edited_summary.strip():
                raise ValueError("edited_summary is required for edit")
            h["compact_summary"] = _clip(edited_summary, 600)
        elif action == "reject":
            h["status"] = "rejected"
            before = len(st["items"])
            st["items"] = [x for x in st["items"] if x["handoff_id"] != handoff_id]
            if len(st["items"]) != before:
                st["version"] += 1
        else:  # approve or pin
            h["status"] = "approved"
            h["pinned"] = h["pinned"] or action == "pin"
            if all(x["handoff_id"] != handoff_id for x in st["items"]):
                st["items"].append(h)
            st["version"] += 1
        return dict(h)


def list_handoffs(session_id, status=None) -> list:
    with _lock:
        items = list(_proposals[session_id].values())
    if status:
        items = [h for h in items if h["status"] == status]
    return sorted(items, key=lambda h: h["created_at"], reverse=True)


def shared_context(session_id) -> dict:
    with _lock:
        st = _state(session_id)
        return {"version": st["version"], "items": [dict(x) for x in st["items"]]}


# ------------------------------------------------------------ context packet
def build_context_packet(session_id, query="", budget_chars=1500) -> str:
    """Compact text for an agent prompt, built ONLY from approved items.

    Pinned items are always included. Other items are included when they share a
    meaningful word with the query. Newest first, cut at the character budget.
    """
    with _lock:
        items = [dict(x) for x in _state(session_id)["items"]]
    if not items:
        return ""

    q = _words(query)

    def text_of(h):
        return " ".join([h["compact_summary"], *h["relevant_facts"], *h["decisions"], *h["unresolved_items"]])

    picked = [h for h in items if h["pinned"] or (q & _words(text_of(h)))]
    picked.sort(key=lambda h: (h["pinned"], h["created_at"]), reverse=True)

    lines, used = [], 0
    for h in picked:
        parts = [h["compact_summary"]]
        if h["relevant_facts"]:
            parts.append("Facts: " + "; ".join(h["relevant_facts"][:4]))
        if h["decisions"]:
            parts.append("Decisions: " + "; ".join(h["decisions"][:3]))
        if h["unresolved_items"]:
            parts.append("Open: " + "; ".join(h["unresolved_items"][:3]))
        block = "- " + " | ".join(parts)
        if used + len(block) > budget_chars:
            break
        lines.append(block)
        used += len(block)
    return "\n".join(lines)


# ------------------------------------------------------- private agent memory
def remember(agent: str, session_id: str, entry, maxlen: int = 6) -> None:
    """Private working memory, one namespace per (agent, session)."""
    with _lock:
        _memory.setdefault((agent, session_id), deque(maxlen=maxlen)).append(entry)


def recall(agent: str, session_id: str) -> list:
    with _lock:
        return list(_memory.get((agent, session_id), []))