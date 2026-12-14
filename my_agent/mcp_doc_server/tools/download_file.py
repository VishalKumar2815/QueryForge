"""Token-based download route for FastAPI."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from mcp_doc_server.utils import storage

router = APIRouter()


@router.get("/download/{token}")
def download_file(token: str):
    record = storage.get_file(token)
    if not record:
        raise HTTPException(status_code=404, detail="File not found")
    return Response(
        content=record["data"],
        media_type=record["mimetype"],
        headers={
            "Content-Disposition": f'attachment; filename="{record["filename"]}"'
        },
    )