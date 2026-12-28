from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter()

PROJECT_DIR = Path(__file__).resolve().parent
PAGE_DIR = PROJECT_DIR / "templates"


print("Pages directory:", PAGE_DIR)
print("Landing page exists:", (PAGE_DIR / "landing.html").is_file())


def _page_response(filename: str) -> FileResponse:
    """Return an HTML page, or a clear 404 if the file is missing."""
    page_path = PAGE_DIR / filename

    if not page_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Page '{filename}' was not found at {page_path}",
        )

    return FileResponse(page_path, media_type="text/html")


@router.get("/", include_in_schema=False)
async def landing_page():
    return _page_response("landing.html")



@router.get("/app", include_in_schema=False)
async def application_page():
    # Authentication protection will be added in the auth integration phase.
    return _page_response("index.html")