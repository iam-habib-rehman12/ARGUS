"""Launch the Argus monitoring HTTP server and dashboard (PSD §27).

Runs out-of-the-box using Python's standard `http.server.ThreadingHTTPServer`
when `uvicorn` / `fastapi` are not installed in the locked environment, or via
`uvicorn` when `--use-fastapi` is passed in a backend runtime overlay.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from argus.api.service import MonitoringApp, create_fastapi_app  # noqa: E402
from argus.api.storage import MonitoringStorage  # noqa: E402


DEFAULT_DB_PATH = REPOSITORY_ROOT / "outputs/monitoring_service/argus_monitor.sqlite3"


def make_stdlib_handler(app: MonitoringApp):
    class _ArgusHandler(BaseHTTPRequestHandler):
        def _dispatch(self, method: str) -> None:
            parsed = urlparse(self.path)
            body_obj = None
            if method == "POST":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body_obj = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error":"Invalid JSON payload"}')
                    return

            status, content_type, payload = app.handle(
                method,
                parsed.path,
                query_string=parsed.query,
                json_body=body_obj,
            )
            encoded = payload.encode("utf-8") if isinstance(payload, str) else payload
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[argus-api] {fmt % args}" + chr(10))

    return _ArgusHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Argus edge acoustic monitoring API and web dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default 8000).")
    parser.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
        help="Path to SQLite database (defaults to gitignored outputs/).",
    )
    parser.add_argument(
        "--use-fastapi",
        action="store_true",
        help="Serve via FastAPI + Uvicorn instead of stdlib ThreadingHTTPServer.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db_file = Path(args.db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    storage = MonitoringStorage(db_file)

    if args.use_fastapi:
        import uvicorn

        fastapi_app = create_fastapi_app(storage)
        uvicorn.run(fastapi_app, host=args.host, port=args.port)
        return 0

    app = MonitoringApp(storage)
    server = ThreadingHTTPServer((args.host, args.port), make_stdlib_handler(app))
    print(f"Argus Monitoring Dashboard & API listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        storage.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
