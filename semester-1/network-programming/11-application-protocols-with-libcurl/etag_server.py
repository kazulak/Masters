"""A small HTTP server for trying conditional GETs: etag_server.py PORT FILE

GET serves FILE with an ETag, a hash of its content. A request whose
If-None-Match carries that ETag gets 304 Not Modified and no body. Every
response is logged to standard error with its status.
"""
import hashlib
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = Path(self.server.file).read_bytes()
        etag = '"' + hashlib.sha256(body).hexdigest()[:16] + '"'
        if etag in self.headers.get("If-None-Match", ""):
            self.send_response(304)
            self.send_header("ETag", etag)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("ETag", etag)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler)
    server.file = sys.argv[2]
    print(f"serving {sys.argv[2]} on port {sys.argv[1]}", flush=True)
    server.serve_forever()
