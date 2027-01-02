"""Read-only local product-document access through a filesystem MCP server."""

from pathlib import Path
import shutil

from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_ROOT = PROJECT_ROOT / 'accessible_files'
FILESYSTEM_READ_TOOLS = frozenset({'list_directory', 'read_text_file', 'read_file'})


def create_filesystem_toolset() -> McpToolset:
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=shutil.which('npx') or 'npx',
                args=[
                    '--offline', '--no-install',
                    '@modelcontextprotocol/server-filesystem',
                    '--read-only', '--confine-roots', str(DOCUMENTS_ROOT),
                ],
                cwd=str(PROJECT_ROOT),
            ),
            timeout=20,
        ),
        tool_filter=sorted(FILESYSTEM_READ_TOOLS),
        tool_list_cache_ttl_seconds=60,
    )
