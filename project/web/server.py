#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
FIELDS = ["program", "mode", "procs", "threads", "trials", "time_s",
          "estimate", "reference", "abs_error", "std_error"]
MODES = {"pi", "option", "both"}
CORES = os.cpu_count() or 4
run_lock = threading.Lock()


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown CPU"


def build_cmd(kind, mode, n, p, t):
    if kind == "seq":
        return ["./bin/seq_mc", "-m", mode, "-n", n, "-c"], f"./bin/seq_mc -m {mode} -n {n}"
    script = 'source scripts/mpi_env.sh && run_hybrid "$@"'
    cmd = ["bash", "-c", script, "run", str(p), str(t), "-m", mode, "-n", n, "-c"]
    shown = f"OMP_NUM_THREADS={t} mpirun -np {p} --bind-to none ./bin/hybrid_mc -m {mode} -n {n}"
    return cmd, shown


def parse_rows(stdout):
    rows = []
    for line in stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) != len(FIELDS) or parts[0] not in ("seq", "hybrid"):
            continue
        row = dict(zip(FIELDS, parts))
        for k in ("procs", "threads", "trials"):
            row[k] = int(row[k])
        for k in ("time_s", "estimate", "reference", "abs_error", "std_error"):
            row[k] = float(row[k])
        rows.append(row)
    return rows


def validate(body):
    kind = body.get("kind")
    mode = body.get("mode")
    if kind not in ("seq", "hybrid") or mode not in MODES:
        raise ValueError("bad kind or mode")
    n = int(float(body.get("n", 1e8)))
    if not 1_000 <= n <= 10_000_000_000:
        raise ValueError("trials must be between 1e3 and 1e10")
    p = int(body.get("p", 1))
    t = int(body.get("t", 1))
    if not 1 <= p <= 32 or not 1 <= t <= 64:
        raise ValueError("processes must be 1-32 and threads 1-64")
    return kind, mode, str(n), p, t


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s\n" % (fmt % args))

    def send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(WEB, "index.html"), "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/info":
            built = all(os.path.exists(os.path.join(ROOT, "bin", b)) for b in ("seq_mc", "hybrid_mc"))
            self.send_json(200, {"cores": CORES, "cpu": cpu_name(), "built": built})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/run":
            self.send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            kind, mode, n, p, t = validate(json.loads(self.rfile.read(length) or b"{}"))
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            self.send_json(400, {"error": str(e)})
            return

        if not run_lock.acquire(blocking=False):
            self.send_json(409, {"error": "another simulation is already running"})
            return
        try:
            cmd, shown = build_cmd(kind, mode, n, p, t)
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
            rows = parse_rows(proc.stdout)
            if not rows:
                msg = (proc.stderr or proc.stdout).strip()[-600:] or "no output"
                self.send_json(500, {"error": msg, "command": shown})
                return
            self.send_json(200, {"rows": rows, "command": shown})
        except subprocess.TimeoutExpired:
            self.send_json(500, {"error": "simulation timed out"})
        finally:
            run_lock.release()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"open http://localhost:{port}  (ctrl+c to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
