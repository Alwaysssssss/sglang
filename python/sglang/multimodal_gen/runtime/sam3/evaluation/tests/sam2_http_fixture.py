"""Loopback object storage and callback receiver for the legacy HTTP contract."""

import json
import re
from collections import defaultdict
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread


class Bucket:
    def __init__(self, directory):
        self.directory = directory
        self.inputs = {}
        self.outputs = {}
        self.callbacks = defaultdict(list)
        self.download_gate = Event()
        self.download_gate.set()


@contextmanager
def serve_bucket(directory):
    bucket = Bucket(directory)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, length=0, headers=()):
            self.send_response(code)
            self.send_header("Content-Length", str(length))
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()

        def do_HEAD(self):
            self.read_object(head=True)

        def do_GET(self):
            self.read_object(head=False)

        def read_object(self, head):
            path = bucket.inputs.get(self.path)
            if path is None:
                self.reply(404)
                return
            if not head and not bucket.download_gate.wait(30):
                self.reply(503)
                return
            size = path.stat().st_size
            start, end = 0, size - 1
            headers = [("ETag", '"test-object"')]
            partial = self.headers.get("Range")
            if partial:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", partial)
                if not match:
                    self.reply(416)
                    return
                start = int(match[1])
                end = min(int(match[2]), end) if match[2] else end
                headers.append(("Content-Range", f"bytes {start}-{end}/{size}"))
            self.reply(206 if partial else 200, end - start + 1, headers)
            if not head:
                with path.open("rb") as stream:
                    stream.seek(start)
                    self.wfile.write(stream.read(end - start + 1))

        def do_PUT(self):
            path = bucket.outputs.get(self.path)
            if path is None:
                self.reply(404)
                return
            path.write_bytes(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply(200, headers=[("ETag", '"test-upload"')])

        def do_POST(self):
            if not self.path.startswith("/callback/"):
                self.reply(404)
                return
            task = self.path.split("/")[-1]
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bucket.callbacks[task].append(data)
            self.reply(200)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        bucket.url = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield bucket
        finally:
            bucket.download_gate.set()
            server.shutdown()
            thread.join()
