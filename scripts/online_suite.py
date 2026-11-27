"""Start one local target, run the HTTP replay, and stop that same worker."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("autoawq", "marlin", "prefill-dequant"), default="autoawq")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lifecycle-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--clients", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2, 4])
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "worker.log"
    base = f"http://127.0.0.1:{args.port}"
    client = build_opener(ProxyHandler({}))
    worker = [sys.executable, "-u", "-m", "scripts.serve8", "--port", str(args.port),
              "--backend", args.backend, "--policy", "serial", "--kv-budget-tokens",
              "1536" if args.lifecycle_only else "8192"]
    with log.open("x", encoding="utf-8") as out:
        server = subprocess.Popen(worker, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"8B worker exited ({server.returncode}); see {log}")
                try:
                    with client.open(base + "/health", timeout=1) as response:
                        health = json.load(response)
                    if health.get("pid") != server.pid:
                        raise RuntimeError(f"port {args.port} belongs to another process")
                    if health.get("ready"):
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"8B worker startup timed out; see {log}")
            if not args.lifecycle_only:
                subprocess.run([sys.executable, "-u", "-m", "scripts.online_bench", "run", "--base-url", base,
                                "--output-dir", str(directory), "--repeats", str(args.repeats),
                                "--clients", *map(str, args.clients)], cwd=ROOT, check=True)
            lifecycle = [sys.executable, "-u", "-m", "scripts.online_lifecycle", "--base-url", base,
                         "--output", str(directory / "lifecycle.json")]
            if args.lifecycle_only:
                lifecycle.append("--capacity-test")
            subprocess.run(lifecycle, cwd=ROOT, check=True)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
