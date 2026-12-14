"""Step 1 of testing: find out exactly which operations each tool has and what
arguments they take. Touches no document: it only lists tools and calls word_help.

Run:  python explore_word_tools.py
Then send me the file it writes (word_tools_help.txt).
"""
import asyncio
import json
from pathlib import Path

# Change this import to match the file name of your client (the one with WordMcpClient).
from server1_client import WordMcpClient

OUT = Path("word_tools_help.txt")


async def main():
    client = WordMcpClient()
    await client.connect()
    try:
        lines = []

        tools = await client.list_tools()
        lines.append(f"TOTAL TOOLS: {len(tools)}\n")
        for tool in tools:
            lines.append(f"=== {tool.name} : input schema ===")
            lines.append(json.dumps(tool.inputSchema, indent=2))
            lines.append("")

        lines.append("=== word_help (no arguments) ===")
        lines.append(await client.call_tool("word_help", {}))

        OUT.write_text("\n".join(lines), encoding="utf-8")
        print(f"Saved {OUT.resolve()}  ({OUT.stat().st_size} bytes)")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())