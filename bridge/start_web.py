"""Launcher for the Agent-RAG Streamlit web chat."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the Agent-RAG Web Chat")
    parser.add_argument("--port", type=int, default=8502, help="Port to serve the web chat on")
    parser.add_argument("--host", type=str, default="localhost", help="Host to bind to")
    args = parser.parse_args()

    app_path = Path(__file__).resolve().parent / "web_chat.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
        "--server.address",
        args.host,
    ]
    print("Starting Agent-RAG Web Chat: " + " ".join(cmd))
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
