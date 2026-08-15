"""
MCP server registry: read the server configuration from .mcp.json, connect at startup, and hand
the connected servers to the Agent as toolsets.
"""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from mcp.client.stdio import StdioServerParameters, stdio_client
from pydantic_ai.mcp import MCPServer, MCPServerStdio, load_mcp_servers

# Two configuration levels, user and project; on a name clash the project level wins
USER_CONFIG = Path.home() / ".my-claude-code" / "mcp.json"
PROJECT_CONFIG = Path(".mcp.json")

LOG_DIR = Path.home() / ".my-claude-code" / "mcp-logs"


class QuietStdioServer(MCPServerStdio):
    """
    Redirect the server subprocess's stderr to a log file so it does not pollute the terminal UI.
    """

    @asynccontextmanager
    async def client_streams(self):
        params = StdioServerParameters(
            command=self.command, args=list(self.args), env=self.env, cwd=self.cwd
        )
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / f"{self.id}.log", "a") as errlog:
            async with stdio_client(server=params, errlog=errlog) as streams:
                yield streams


@dataclass
class ServerRecord:
    """
    The connection record for one MCP server.
    """
    server: MCPServer
    transport: str = ""
    # pending / connected / failed
    status: str = "pending"
    error: str = ""
    tool_names: list = field(default_factory=list)


# Process-level state; /new and /resume switch sessions without reconnecting
RECORDS: list[ServerRecord] = []
_stack = AsyncExitStack()


def load_servers() -> None:
    """
    Read and merge both configuration levels, rewriting each server's tool prefix into the fully
    qualified mcp__<server>__<tool> form.
    """
    merged = {}
    for config_path in (USER_CONFIG, PROJECT_CONFIG):
        if config_path.is_file():
            for server in load_mcp_servers(config_path):
                if isinstance(server, MCPServerStdio):
                    server = QuietStdioServer(
                        server.command, server.args,
                        env=server.env, cwd=server.cwd, id=server.id,
                    )
                merged[server.id] = server

    for server in merged.values():
        # The trailing underscore completes the fully qualified mcp__<server>__<tool> name
        server.tool_prefix = f"mcp__{server.id}_"
        server.include_instructions = True
        # uvx/npx fetch packages on first launch, so the default 5s is not enough
        server.timeout = 30

    RECORDS.clear()
    RECORDS.extend(
        ServerRecord(server=server, transport=_transport(server))
        for server in merged.values()
    )


def _transport(server: MCPServer) -> str:
    if isinstance(server, MCPServerStdio):
        return "stdio: " + " ".join([server.command, *server.args])
    return f"http: {server.url}"


async def startup() -> str:
    """
    Connect the configured servers concurrently and return a one-line connection summary; an
    individual failure is only recorded and does not affect the other servers or startup.
    """
    load_servers()
    await asyncio.gather(*(_connect(record) for record in RECORDS))

    connected = [r for r in RECORDS if r.status == "connected"]
    failed = [r for r in RECORDS if r.status == "failed"]
    parts = []
    if connected:
        parts.append(
            "Connected MCP servers: " + ", ".join(f"{r.server.id} ({len(r.tool_names)} tools)" for r in connected)
        )
    if failed:
        parts.append("Failed to connect: " + ", ".join(r.server.id for r in failed) + " (see /mcp for details)")
    return "; ".join(parts)


async def _connect(record: ServerRecord) -> None:
    try:
        await _stack.enter_async_context(record.server)
        tools = await record.server.list_tools()
        record.tool_names = [
            f"{record.server.tool_prefix}_{tool.name}" for tool in tools
        ]
        record.status = "connected"
    except Exception as e:
        # Peel the exception group open to get at the innermost error
        while getattr(e, "exceptions", None):
            e = e.exceptions[0]
        record.status = "failed"
        record.error = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


async def shutdown() -> None:
    """
    Disconnect every server on exit; errors caused by an already-dead subprocess are ignored.
    """
    try:
        await _stack.aclose()
    except Exception:
        pass


def active_toolsets() -> list[MCPServer]:
    return [record.server for record in RECORDS if record.status == "connected"]
