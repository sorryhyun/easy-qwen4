"""Chat UI for the SGLang server: serves web/ and proxies /v1/* (streaming) to it.

  .venv/bin/python ui.py [--port 30080] [--host 127.0.0.1] [--backend http://127.0.0.1:30000]
  then open http://127.0.0.1:30080   (--host 0.0.0.0 to reach it from other machines on the LAN)
"""

import argparse
import http.client
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

WEB = Path(__file__).resolve().parent / "web"
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization",
       "proxy-authenticate", "content-length", "host"}


class Handler(SimpleHTTPRequestHandler):
    backend = None
    protocol_version = "HTTP/1.1"  # chunked proxy responses are not valid HTTP/1.0

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/v1/"):
            return self._proxy()
        return super().do_GET()

    def do_POST(self):
        if self.path.startswith("/v1/"):
            return self._proxy()
        self.send_error(404)

    def _proxy(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        conn = http.client.HTTPConnection(self.backend.hostname, self.backend.port, timeout=3600)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        try:
            conn.request(self.command, self.path, body=body or None, headers=headers)
            r = conn.getresponse()
        except OSError as e:
            self.send_error(502, f"backend unreachable: {e}")
            return
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            while chunk := r.read1(65536):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):  # client pressed stop
            pass
        finally:
            conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30080)
    ap.add_argument("--backend", default="http://127.0.0.1:30000")
    a = ap.parse_args()
    Handler.backend = urlparse(a.backend)
    srv = ThreadingHTTPServer((a.host, a.port), partial(Handler, directory=str(WEB)))
    print(f"chat UI on http://{a.host}:{a.port}  (backend {a.backend})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
