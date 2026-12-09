"""Serve the TUI in a browser tab (`make serve`).

textual-serve starts one app process per browser tab on this machine and
streams its screen over a websocket. The app still runs here, so the
Speech-to-speech screen uses this machine's microphone and speakers, and the
browser only shows the terminal.

It listens on localhost only. The app holds your API keys, so do not bind it
to a public interface.
"""

from __future__ import annotations

import os
import shlex
import sys

DEFAULT_PORT = 8000


def main() -> None:
    try:
        from textual_serve.server import Server
    except ImportError:
        raise SystemExit("make serve needs textual-serve: run `poetry install --extras web`.")
    port = int(os.environ.get("SERVE_PORT", DEFAULT_PORT))
    command = f"{shlex.quote(sys.executable)} -m sample_ai_api_unified"
    Server(command, host="localhost", port=port, title="ai-api-unified sample").serve()


if __name__ == "__main__":
    main()
