"""Launch the IR System web dashboard."""

import uvicorn


def main() -> None:
    # reload=False keeps the in-memory index alive between requests.
    # Set IR_UI_RELOAD=1 to enable auto-reload during frontend development.
    import os

    reload = os.environ.get("IR_UI_RELOAD", "").strip() in ("1", "true", "yes")
    uvicorn.run("ui.api:app", host="127.0.0.1", port=8080, reload=reload)


if __name__ == "__main__":
    main()
