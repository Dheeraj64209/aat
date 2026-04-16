"""
Entry point — starts the FastAPI server.

    python run.py
"""

import uvicorn
from config import settings


def main() -> None:
    uvicorn.run(
        "server.app:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
        log_level="info",
    )


if __name__ == "__main__":
    main()
