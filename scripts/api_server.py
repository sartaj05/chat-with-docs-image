"""Run the versioned FastAPI service."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "api:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", os.getenv("PORT", "8000"))),
        reload=os.getenv("API_RELOAD", "false").lower() in {"1", "true", "yes"},
    )


if __name__ == "__main__":
    main()
