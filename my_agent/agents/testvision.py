"""Standalone test for vision_agent. Run from the my_agent folder:
    python test_vision.py
"""
import asyncio
import shutil
import uuid
from pathlib import Path

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.tool_guard import DOCS_DIR
from agents.visionagent import vision_agent

SOURCE_IMAGE = r"C:/Users/HP/OneDrive/Desktop/Vishal image.jpeg"   # change to any test image
QUESTION = "What type of document is this? Do not read out any ID numbers."


def save_image(file_path: str) -> str:
    """Copy the image INTO DOCS_DIR, the only folder look_at_image may read."""
    source = Path(file_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Image not found: {source}")
    dest_dir = Path(DOCS_DIR) / "vision_test"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{uuid.uuid4().hex}{source.suffix.lower()}"
    shutil.copy2(source, dest)
    return str(dest.resolve())


async def main():
    image_path = save_image(SOURCE_IMAGE)
    print("Image saved at:", image_path)

    session_service = InMemorySessionService()
    runner = Runner(agent=vision_agent, app_name="vision_test", session_service=session_service)
    await session_service.create_session(app_name="vision_test", user_id="user", session_id="test_1")

    message = (
        f"An image '{Path(image_path).name}' was just uploaded. Image path: {image_path}\n"
        f"It can be analyzed (describe, read text, explain a chart).\n\n{QUESTION}"
    )
    content = types.Content(role="user", parts=[types.Part(text=message)])

    async for event in runner.run_async(user_id="user", session_id="test_1", new_message=content):
        err = getattr(event, "error_message", None)
        if err:
            print("ERROR:", err)
            return
        for part in (event.content.parts if event.content and event.content.parts else []):
            if part.function_call:
                print("TOOL CALL:", part.function_call.name, dict(part.function_call.args))
        if event.is_final_response() and event.content and event.content.parts:
            print("\nANSWER:\n", "".join(p.text for p in event.content.parts if p.text))


if __name__ == "__main__":
    asyncio.run(main())