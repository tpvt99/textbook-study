"""Tiny headless-Chrome driver (Chrome DevTools Protocol) for tests that run the browser engine."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import websockets

CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StaticServer:
    def __init__(self, root: Path):
        from studyengine.static_build import _SpaHandler

        self.port = free_port()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), partial(_SpaHandler, directory=str(root)))
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()


class Browser:
    """Synchronous wrapper: Browser(url).js("expression") evaluates in the page and returns the value."""

    def __init__(self, url: str):
        self.url = url
        self.port = free_port()
        self.profile = tempfile.mkdtemp(prefix="chrome-test-")
        self.proc = subprocess.Popen(
            [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", f"--remote-debugging-port={self.port}",
             f"--user-data-dir={self.profile}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.loop = asyncio.new_event_loop()
        self.i = 0
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json"))
                page = next(t for t in tabs if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("Chrome did not start")
        self.ws = self.loop.run_until_complete(websockets.connect(page["webSocketDebuggerUrl"], max_size=100_000_000))
        self.call("Runtime.enable")
        self.call("Page.enable")
        self.call("Page.navigate", url=url)
        self.wait("document.readyState === 'complete'")

    def call(self, method, **params):
        async def go():
            self.i += 1
            mid = self.i
            await self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
            while True:
                msg = json.loads(await self.ws.recv())
                if msg.get("id") == mid:
                    if "error" in msg:
                        raise RuntimeError(msg["error"])
                    return msg["result"]
        return self.loop.run_until_complete(go())

    def js(self, expr: str):
        r = self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            d = r["exceptionDetails"]
            raise RuntimeError(d.get("exception", {}).get("description") or d)
        return r["result"].get("value")

    def wait(self, cond: str, timeout: float = 15):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if self.js(f"!!({cond})"):
                    return
            except RuntimeError:
                pass
            time.sleep(0.1)
        raise TimeoutError(cond)

    def close(self):
        try:
            self.loop.run_until_complete(self.ws.close())
        finally:
            self.proc.terminate()
            self.proc.wait(timeout=10)
            shutil.rmtree(self.profile, ignore_errors=True)
