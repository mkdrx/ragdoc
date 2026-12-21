"""`ragdoc` command: start the API server (uv run ragdoc --reload)."""

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAGDoc API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Reload on code changes")
    args = parser.parse_args()
    uvicorn.run("ragdoc.main:app", host=args.host, port=args.port, reload=args.reload)
