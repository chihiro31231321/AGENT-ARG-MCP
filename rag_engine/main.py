import sys

from src.mcp_server.server import run_stdio_server


def main() -> int:
    """Start the RAG MCP server over stdio."""
    return run_stdio_server()


if __name__ == "__main__":
    sys.exit(main())
