"""Serve the local Qwen3-8B-AWQ target over InferLab's request and SSE routes."""
import argparse
import json
import os
import signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from src.online8 import Limits, OnlineBroker, ServiceError


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 15

    def log_message(self, format, *args):
        pass

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            # A keep-alive client may close before sending its next request.
            self.close_connection = True

    @property
    def broker(self):
        return self.server.broker

    def _json(self, status, payload):
        data = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if status >= 400:
            self.send_header("Connection", "close")
        if status == 429:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ServiceError(411, "Content-Length is required")
        try:
            length = int(raw_length)
        except ValueError:
            raise ServiceError(400, "invalid Content-Length") from None
        if not 0 < length <= 256 * 1024:
            raise ServiceError(413, "request body must be between 1 byte and 256 KiB")
        try:
            return json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError, RecursionError):
            raise ServiceError(400, "malformed JSON") from None

    def _stream(self, rid):
        with self.broker.subscribe(rid) as events:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            for event in events:
                frame = (f"event: {event['type']}\ndata: {json.dumps(event, allow_nan=False)}\n\n"
                         if event is not None else ": heartbeat\n\n")
                self.wfile.write(frame.encode())
                self.wfile.flush()

    def _route(self):
        parts = urlsplit(self.path).path.strip("/").split("/")
        if self.command == "POST" and parts == ["requests"]:
            self._json(202, self.broker.submit(self._body()))
        elif self.command == "POST" and parts == ["policy"]:
            self._json(200, self.broker.set_policy(self._body()))
        elif self.command == "GET" and parts == ["health"]:
            self._json(200, self.broker.health())
        elif len(parts) == 2 and parts[0] == "requests" and self.command == "GET":
            self._json(200, self.broker.get(parts[1]))
        elif len(parts) == 2 and parts[0] == "requests" and self.command == "DELETE":
            self._json(202, self.broker.cancel(parts[1]))
        elif (len(parts) == 3 and parts[0] == "requests" and parts[2] == "events"
              and self.command == "GET"):
            self._stream(parts[1])
        else:
            raise ServiceError(404, "unknown route")

    def _dispatch(self):
        try:
            self._route()
        except ServiceError as exc:
            self._json(exc.status, {"detail": str(exc)})
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    do_GET = do_POST = do_DELETE = _dispatch


class LocalServer(ThreadingHTTPServer):
    request_queue_size = 64

    def __init__(self, port):
        super().__init__(("127.0.0.1", port), Handler)


def main():
    defaults = Limits()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--policy", choices=("serial", "interleaved"), default="serial")
    parser.add_argument("--chunk-size", type=int, default=64, help="interleaved prefill quantum in tokens")
    parser.add_argument("--kv-budget-tokens", type=int, default=defaults.kv_budget_tokens)
    parser.add_argument("--max-active", type=int, default=defaults.max_active)
    parser.add_argument("--max-pending", type=int, default=defaults.max_pending)
    parser.add_argument("--max-context", type=int, default=defaults.max_context)
    parser.add_argument("--max-output-tokens", type=int, default=defaults.max_output_tokens)
    parser.add_argument("--timeout-seconds", type=float, default=defaults.timeout_seconds)
    parser.add_argument("--model", type=Path, default=os.environ.get("SPECDECODE_TARGET"))
    parser.add_argument("--backend", choices=("autoawq", "marlin", "prefill-dequant"), default="autoawq")
    parser.add_argument("--marlin-library", type=Path)
    parser.add_argument("--awq-split", choices=("single", "installed"), default="single",
                        help="use installed split-K only as a plain AutoAWQ control")
    args = parser.parse_args()
    if args.awq_split == "installed" and args.backend != "autoawq":
        parser.error("--awq-split installed requires --backend autoawq")
    if args.model is None or not all(k in os.environ for k in
                                      ("SPECDECODE_ROOT", "SPECDECODE_TARGET", "SPECDECODE_DRAFT")):
        parser.error("source scripts/env.sh to select the local runtime and checkpoint")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    limits = Limits(max_active=args.max_active, max_pending=args.max_pending, max_context=args.max_context,
                    max_output_tokens=args.max_output_tokens, kv_budget_tokens=args.kv_budget_tokens,
                    timeout_seconds=args.timeout_seconds)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        # Bind before the costly checkpoint load so a busy localhost port fails promptly.
        with LocalServer(args.port) as server:
            from src.online8_qwen import resident_target

            with resident_target(args.model, args.backend, args.awq_split,
                                 args.max_context, args.marlin_library) as backend:
                broker = server.broker = OnlineBroker(backend, limits, args.policy, args.chunk_size)
                broker.start()
                try:
                    print(json.dumps(dict(port=server.server_port, **broker.health())), flush=True)
                    server.serve_forever(poll_interval=.1)
                finally:
                    broker.close()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
