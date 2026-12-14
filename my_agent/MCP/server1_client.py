"""MCP client for the third-party KitchenSink4Word server (stdio).

Difference from a one-shot script: the connection is kept OPEN between calls,
so you can list tools once and then call them many times (e.g. from an agent).
"""
import asyncio
import logging
import shutil
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

log = logging.getLogger("word_mcp")


class WordMcpClient:
    def __init__(self, command: str = "kitchensink4word", args: list[str] | None = None,
                 env: dict[str, str] | None = None, init_timeout: float = 120.0,
                 call_timeout: float = 120.0):
        self.params = StdioServerParameters(command=command, args=args or [], env=env)
        self.init_timeout = init_timeout
        self.call_timeout = call_timeout
        self.session: ClientSession | None = None
        self._stack = AsyncExitStack()
        self._errlog_path = Path("word_mcp_server_stderr.log")
        self._errlog = None

    async def connect(self):
        # Fail early with a clear message instead of a vague FileNotFoundError.
        if shutil.which(self.params.command) is None:
            raise RuntimeError(
                f"'{self.params.command}' was not found on PATH. Activate the virtualenv where "
                "kitchensink4word is installed, give the full path to the .exe, "
                "or use command='uvx' with args=['kitchensink4word']."
            )
        # The server's own error output goes to a file, so we can show it if startup fails.
        self._errlog = open(self._errlog_path, "w", encoding="utf-8")
        try:
            read, write = await self._stack.enter_async_context(
                stdio_client(self.params, errlog=self._errlog)
            )
            self.session = await self._stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(self.session.initialize(), timeout=self.init_timeout)
        except BaseException as error:
            await self.close()                      # clean up in the same task, then report
            detail = self._errlog_path.read_text(encoding="utf-8", errors="replace").strip()
            if detail:
                raise RuntimeError(f"Could not start the server. Its error output:\n{detail}") from error
            raise
        log.info("Connected to KitchenSink4Word")

    async def list_tools(self):
        # Call this again after switching a tool pack on or off: the tool list can change.
        return (await self.session.list_tools()).tools

    async def call_tool(self, name: str, arguments: dict | None = None) -> str:
        result = await asyncio.wait_for(
            self.session.call_tool(name, arguments or {}), timeout=self.call_timeout
        )
        text = "\n".join(
            block.text for block in result.content if getattr(block, "type", "") == "text"
        )
        if result.isError:
            raise RuntimeError(f"Tool '{name}' failed: {text}")
        return text

    async def close(self):
        await self._stack.aclose()
        self.session = None
        if self._errlog is not None:
            self._errlog.close()
            self._errlog = None


async def main():
    logging.basicConfig(level=logging.INFO)
    # env=None passes only a minimal default environment. To change the server's mode,
    # pass it explicitly, e.g. env={"KS4W_MODE": "full"} or {"KS4W_READ_ONLY": "1"}.
    client = WordMcpClient()
    await client.connect()
    try:
        tools = await client.list_tools()
        print(f"Total tools: {len(tools)}")
        for tool in tools:
            first_line = (tool.description or "").strip().split("\n")[0]
            print(f"- {tool.name}: {first_line}")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())