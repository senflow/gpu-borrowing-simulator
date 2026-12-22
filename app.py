import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from model import CPU_FACTORS, DEFAULT, MODELS, NOTES, PRESETS, simulate


def reference():
    return json.loads((NOTES / "xmaas.json").read_text())


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, code=200, kind="application/json"):
        data = (
            body
            if isinstance(body, bytes)
            else json.dumps(body, allow_nan=False).encode()
        )
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply(
                Path(__file__).with_name("index.html").read_bytes(), kind="text/html"
            )
        elif self.path == "/defaults":
            self.reply(
                {
                    "config": dict(DEFAULT, cluster=True, pricing="fixed", traffic_rate=0),
                    "xmaas": reference(),
                    "presets": PRESETS,
                    "weights": {k: v[0] for k, v in MODELS.items()},
                    "cpuFactors": CPU_FACTORS,
                }
            )
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if (
                self.path != "/run"
                or not 0 < length < 16384
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError("请求格式错误")
            params = json.loads(self.rfile.read(length))
            if not isinstance(params, dict):
                raise TypeError("配置必须为 JSON 对象")
            self.reply(simulate(params))
        except (ValueError, TypeError, KeyError, OverflowError) as err:
            self.reply({"error": str(err)}, 400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        config = json.loads(args.config.read_text()) if args.config else {}
        args.output.write_text(
            json.dumps(simulate(config), ensure_ascii=False, allow_nan=False)
        )
    else:
        print(f"http://127.0.0.1:{args.port}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
