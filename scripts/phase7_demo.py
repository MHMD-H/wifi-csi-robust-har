"""Run the loopback-only API used by the Phase 7 frontend."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from urllib.parse import urlsplit

from scripts.phase7_data import EXAMPLES, WIMANS, Wallhack, wimans_samples

WALLHACK = Wallhack()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload, mime="application/json", headers=()):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def json(self, data, status=200):
        self.reply(status, json.dumps(data, allow_nan=False).encode())

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path == "/":
                self.reply(200, b"Phase 7 API. Open the Next.js frontend at http://127.0.0.1:3000.\n",
                           "text/plain; charset=utf-8")
            elif path == "/demo-api/wimans":
                self.json(wimans_samples())
            elif path == "/demo-api/results":
                self.json(WALLHACK.results())
            elif path.startswith("/demo-api/replay/") and path.rsplit("/", 1)[1] in EXAMPLES:
                self.json(WALLHACK.replay(path.rsplit("/", 1)[1]))
            elif re.fullmatch(r"/demo-api/video/act_\d+_\d+\.mp4", path):
                self.video(WIMANS / "video" / path.rsplit("/", 1)[1])
            else:
                self.json({"error": "Unknown demo resource"}, 404)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            self.json({"error": str(exc)}, 503)

    def video(self, path):
        if not path.is_file():
            self.json({"error": "Local MP4 unavailable"}, 404)
            return
        data = path.read_bytes()
        size = len(data)
        headers = [("Accept-Ranges", "bytes")]
        request_range = self.headers.get("Range")
        if request_range:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", request_range)
            if match and any(match.groups()):
                first, last = match.groups()
                start = int(first) if first else max(0, size - int(last))
                end = min(int(last), size - 1) if first and last else size - 1
                if start <= end:
                    headers.append(("Content-Range", f"bytes {start}-{end}/{size}"))
                    self.reply(206, data[start:end + 1], "video/mp4", headers)
                    return
            self.reply(416, b"", "video/mp4", [("Content-Range", f"bytes */{size}")])
            return
        self.reply(200, data, "video/mp4", headers)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("Phase 7 local demo: http://127.0.0.1:8765", flush=True)
        server.serve_forever()
