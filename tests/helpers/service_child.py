"""Tiny HTTP child process used by orchestrator tests."""

from __future__ import annotations

import argparse
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

START = time.monotonic()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--pid-file", required=True)
    parser.add_argument("--unhealthy-after", type=float, default=0.0)
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_response(404)
                self.end_headers()
                return
            unhealthy = args.unhealthy_after > 0 and (time.monotonic() - START) > args.unhealthy_after
            self.send_response(503 if unhealthy else 200)
            self.end_headers()
            self.wfile.write(b"bad" if unhealthy else b"ok")

        def log_message(self, *args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    with open(args.pid_file, "w", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
