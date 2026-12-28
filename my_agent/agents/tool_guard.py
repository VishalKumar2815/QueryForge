"""Safety + visibility layer for the MCP conversion agent.

Plugged into mcp_agent as before_tool_callback / after_tool_callback:

  before_tool  -> logs WHICH MCP tool the agent chose and with WHAT arguments, then
                  blocks the call if it is unsafe or the wrong tool for the file
                  (the agent receives the error text and can correct itself).
  after_tool   -> logs the result and records any output file / download token so
                  main.py can build the download link without guessing.

main.py calls start_turn() once per /chat request. The turn log lives in a ContextVar,
so two users chatting at the same time never see each other's files.
"""
import json
import logging
import re
import time
from contextvars import ContextVar
from pathlib import Path

logger = logging.getLogger("mcp-guard")

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = "D:/Cursor files/GoogleADK/my_agent/docs"                     # uploads live here (one sub-folder per chat)
CONVERTED_DB = BASE_DIR / "converted_files.db"     # shared with the MCP server process
MAX_FILE_MB = 25

# Where a tool may report its OUTPUT file (so main.py can store it for download).
OUTPUT_ROOTS = [DOCS_DIR, BASE_DIR / "mcp_doc_server"]
OUTPUT_EXTS = {".pdf", ".docx", ".csv", ".json", ".md", ".html", ".png", ".jpg", ".jpeg", ".webp"}

# tool name -> input extensions it accepts
TOOL_INPUTS = {
    "docx_to_pdf": {".docx"},
    "pdf_to_docx": {".pdf"},
    "json_to_csv": {".json"},
    "csv_to_json": {".csv"},
    "html_to_markdown": {".html", ".htm"},
    "markdown_to_html": {".md", ".markdown"},
    "image_convert": {".png", ".jpg", ".jpeg", ".webp"},
    "image_compress": {".png", ".jpg", ".jpeg", ".webp"},
}
ALLOWED_TOOLS = list(TOOL_INPUTS)                  # also pass to McpToolset(tool_filter=...)

EXT_TO_TOOL = {
    ".docx": "docx_to_pdf", ".pdf": "pdf_to_docx", ".json": "json_to_csv", ".csv": "csv_to_json",
    ".html": "html_to_markdown", ".htm": "html_to_markdown", ".md": "markdown_to_html",
    ".markdown": "markdown_to_html", ".png": "image_convert", ".jpg": "image_convert",
    ".jpeg": "image_convert", ".webp": "image_convert",
}
IMAGE_FORMATS = {"png", "jpg", "jpeg", "webp"}
DOWNLOAD_RE = re.compile(r"/download/([0-9a-f]{32})")

_turn: ContextVar = ContextVar("mcp_turn", default=None)


def start_turn() -> dict:
    """Call once per request, before ask_agent(). Returns the log the callbacks fill in."""
    turn = {"calls": [], "tokens": [], "outputs": []}
    _turn.set(turn)
    return turn


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _validate(name: str, args: dict):
    """Return an error string if the call must be blocked, else None. May clamp numeric args."""
    if name not in TOOL_INPUTS:
        return f"Tool '{name}' is not allowed. Allowed tools: {', '.join(ALLOWED_TOOLS)}."

    raw = args.get("input_path")
    if not isinstance(raw, str) or not raw.strip():
        return "input_path is required. Use the exact file path given in the IMPORTANT note."
    if "\x00" in raw or "://" in raw or raw.startswith("\\\\"):
        return "input_path must be a local file path from the uploads folder."

    src = Path(raw)
    if not _inside(src, DOCS_DIR):
        return ("input_path must be the uploaded file. Use the exact path from the "
                "IMPORTANT note and do not change or re-derive it.")
    if not src.is_file():
        return f"File not found: {src.name}. Ask the user to upload it again."
    if src.stat().st_size > MAX_FILE_MB * 1024 * 1024:
        return f"File is larger than {MAX_FILE_MB} MB."

    ext = src.suffix.lower()
    if ext not in TOOL_INPUTS[name]:
        better = EXT_TO_TOOL.get(ext)
        hint = f" For a '{ext}' file use '{better}'." if better else " This file type cannot be converted."
        return f"'{name}' accepts {', '.join(sorted(TOOL_INPUTS[name]))} but got '{ext}'.{hint}"

    out = args.get("output_path")
    if out:
        if not isinstance(out, str) or "\x00" in out or not _inside(Path(out), DOCS_DIR):
            return "output_path must stay inside the uploads folder. Leave it empty to keep the file name."

    if name == "image_convert":
        fmt = str(args.get("target_format", "")).lower().lstrip(".")
        if fmt not in IMAGE_FORMATS:
            return "target_format must be one of: png, jpg, jpeg, webp."
        args["target_format"] = fmt
    if name == "image_compress":
        try:
            args["quality"] = max(1, min(95, int(args.get("quality", 75))))
            if args.get("max_dimension") is not None:
                args["max_dimension"] = max(16, min(10000, int(args["max_dimension"])))
        except (TypeError, ValueError):
            return "quality and max_dimension must be numbers."
    return None


def before_tool(tool, args, tool_context):
    name = getattr(tool, "name", str(tool))
    record = {"tool": name, "args": dict(args), "ts": time.time()}
    turn = _turn.get()
    if turn is not None:
        turn["calls"].append(record)
    logger.info("MCP call -> %s %s", name, args)

    error = _validate(name, args)
    if error:
        record["blocked"] = error
        record["ok"] = False
        logger.warning("MCP call BLOCKED (%s): %s", name, error)
        return {"success": False, "error": error}      # returned to the agent instead of calling the tool
    return None


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)
    elif obj is not None and hasattr(obj, "text"):      # MCP TextContent objects
        yield str(obj.text)


def _parsed(texts):
    for t in texts:
        t = t.strip()
        if t.startswith(("{", "[")):
            try:
                yield json.loads(t)
            except ValueError:
                pass


def _walk(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj


def after_tool(tool, args, tool_context, tool_response):
    name = getattr(tool, "name", str(tool))
    texts = list(_strings(tool_response))
    docs = list(_parsed(texts))

    failed = bool(isinstance(tool_response, dict) and tool_response.get("isError"))
    failed = failed or any(isinstance(d, dict) and d.get("success") is False for d in docs)

    tokens = DOWNLOAD_RE.findall("\n".join(texts))

    outputs = []
    src = None
    try:
        src = Path(args.get("input_path", "")).resolve()
    except (OSError, ValueError):
        pass
    for value in (v for d in docs for v in _walk(d)):
        if not isinstance(value, str) or len(value) > 400 or "\x00" in value:
            continue
        p = Path(value)
        try:
            if (p.suffix.lower() in OUTPUT_EXTS and p.is_file() and p.resolve() != src
                    and any(_inside(p, r) for r in OUTPUT_ROOTS)):
                outputs.append(str(p.resolve()))
        except OSError:
            continue

    turn = _turn.get()
    for rec in reversed(turn["calls"] if turn else []):
        if rec["tool"] == name and "ok" not in rec:
            rec["ok"] = not failed
            rec["preview"] = " ".join(texts)[:300]
            break
    if turn is not None and not failed:
        turn["tokens"].extend(t for t in tokens if t not in turn["tokens"])
        turn["outputs"].extend(o for o in outputs if o not in turn["outputs"])

    logger.info("MCP result <- %s ok=%s token=%s outputs=%s", name, not failed, tokens, outputs)
    return None                                          # keep the tool's own response unchanged
