# Contributor: Yanal (yanal04)
# Team 15 - Phase 2
# Contribution: Web Interface and Compression
"""Local Python web application. Run: python app.py"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from engine import search, evaluate, DEMO, EVALUATION_DRAFT, DOCUMENTS

STATIC = Path(__file__).resolve().parent / "static"

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def json(self, data, status=200):
        self.respond(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")
    def do_GET(self):
        path = urlparse(self.path).path
        files = {"/": ("index.html","text/html; charset=utf-8"),
                 "/style.css": ("style.css","text/css; charset=utf-8"),
                 "/app.js": ("app.js","text/javascript; charset=utf-8")}
        if path in files:
            filename, kind = files[path]
            self.respond(200, (STATIC/filename).read_bytes(), kind)
        elif path == "/api/config":
            self.json({"demo": DEMO, "evaluation_draft": EVALUATION_DRAFT, "document_count": len(DOCUMENTS)})
        elif path == "/api/evaluation":
            try:
                self.json(evaluate())
            except (ValueError, OSError) as e:
                self.json({"error": str(e)}, 400)
        else:
            self.send_error(404)
    def do_POST(self):
        if self.path != "/api/search":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 1 or size > 65536:
                raise ValueError("Invalid request size.")
            data = json.loads(self.rfile.read(size))
            query = data.get("query", "")
            mode = data.get("mode", "ranked")
            if not isinstance(query, str) or len(query) > 500:
                raise ValueError("Query must be text, up to 500 characters.")
            top_k = int(data.get("top_k", 5))
            if top_k not in (5, 10, 20):
                raise ValueError("Select Top K: 5, 10 or 20.")
            self.json(search(query, mode, top_k, bool(data.get("expand"))))
        except (ValueError, TypeError, AttributeError) as e:
            self.json({"error": str(e)}, 400)

if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("IR Search Engine: http://127.0.0.1:8000", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
