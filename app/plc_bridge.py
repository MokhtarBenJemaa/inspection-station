"""Bridge between Streamlit (synchronous, re-runs the script on every click) and
PlcLink (asyncio, needs a long-lived event loop for its heartbeat task).

Design
------
* ONE asyncio event loop runs forever in a daemon background thread (`AsyncLoopThread`).
* The PlcLink object is created, connected, used and disconnected *inside* that loop.
  Streamlit code submits coroutines with ``asyncio.run_coroutine_threadsafe`` and waits
  for the result with a timeout, so the heartbeat keeps running between reruns.
* `PlcBridge` is stored with ``st.cache_resource`` by the app (one per server process,
  i.e. one OPC UA session for the single PLC), and closed by ``atexit``.

This module does not import Streamlit, so it can be tested on its own.
"""

from __future__ import annotations

import asyncio
import atexit
import importlib
import logging
import os
import sys
import threading
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Callable, Coroutine

log = logging.getLogger("plc_bridge")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def import_plc_link_class():
    """Import ``PlcLink`` from a sibling ``plc_link.py`` without copying it.

    Search order: $PLC_LINK_DIR, the project root (where plc_link.py lives in this repo), then two
    fallbacks for older layouts: <project root>/plc_loop/ and a plc_loop/ folder next to the project root.
    """
    candidates = [os.environ.get("PLC_LINK_DIR"), PROJECT_ROOT, PROJECT_ROOT / "plc_loop",
                  PROJECT_ROOT.parent / "plc_loop"]
    for c in candidates:
        if c and (Path(c) / "plc_link.py").is_file() and str(c) not in sys.path:
            sys.path.insert(0, str(c))
    try:
        return importlib.import_module("plc_link").PlcLink
    except ModuleNotFoundError as e:
        if e.name == "plc_link":
            raise ImportError(
                "plc_link.py not found. Keep it in the project root (next to app/), "
                "or set the environment variable PLC_LINK_DIR to its folder.") from e
        raise  # e.g. asyncua missing


class AsyncLoopThread:
    """A persistent asyncio loop in a daemon thread."""

    def __init__(self, name: str = "plc-asyncio"):
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()
        # loop stopped: cancel what is left and close
        pending = asyncio.all_tasks(self.loop)
        for t in pending:
            t.cancel()
        if pending:
            self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        self.loop.close()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive() and not self.loop.is_closed()

    def run(self, coro: Coroutine, timeout: float | None = 10.0) -> Any:
        """Run a coroutine on the loop from any other thread and wait for its result."""
        if not self.alive:
            coro.close()
            raise RuntimeError("event loop thread is not running")
        if threading.current_thread() is self._thread:
            coro.close()
            raise RuntimeError("run() called from the loop thread itself (would deadlock)")
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return fut.result(timeout)
        except FutureTimeout:
            fut.cancel()
            raise TimeoutError(f"operation timed out after {timeout} s") from None

    def stop(self, join_timeout: float = 5.0):
        if self.alive:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(join_timeout)


class PlcBridge:
    """Thread-safe synchronous facade over PlcLink for Streamlit.

    Args:
        link_factory: callable(url, user, password, secure) -> PlcLink-like object.
            Defaults to the real PlcLink class (imported lazily). Tests pass a fake.
    """

    def __init__(self, link_factory: Callable[..., Any] | None = None):
        self._factory = link_factory
        self._loop = AsyncLoopThread()
        self._link = None
        self._lock = threading.Lock()      # serialises connect / disconnect / verdicts
        self.last_error: str | None = None
        self.params: dict[str, Any] = {}
        atexit.register(self.close)

    # ------------------------------------------------------------ connection
    @property
    def connected(self) -> bool:
        return self._link is not None

    def connect(self, url: str, user: str | None = None, password: str | None = None,
                secure: bool = False, timeout: float = 20.0) -> None:
        """(Re)connect. Raises on failure and stores the message in ``last_error``."""
        with self._lock:
            self._disconnect_locked()
            factory = self._factory or import_plc_link_class()

            async def _connect():
                # create inside the loop: PlcLink's asyncio.Lock / heartbeat task belong to it
                link = factory(url=url, user=user or None, password=password or None, secure=secure)
                try:
                    await link.connect()
                except BaseException:
                    try:
                        await link.disconnect()
                    except Exception:
                        pass
                    raise
                return link

            try:
                self._link = self._loop.run(_connect(), timeout)
                self.params = {"url": url, "user": user, "secure": secure}
                self.last_error = None
            except Exception as e:
                self._link = None
                self.last_error = f"{type(e).__name__}: {e}"
                raise

    def disconnect(self, timeout: float = 10.0) -> None:
        with self._lock:
            self._disconnect_locked(timeout)

    def _disconnect_locked(self, timeout: float = 10.0):
        link, self._link = self._link, None
        if link is not None:
            try:
                self._loop.run(link.disconnect(), timeout)
            except Exception as e:  # PLC already gone: nothing else to do
                log.warning("disconnect: %s", e)

    def close(self):
        """Disconnect and stop the loop thread (called at interpreter exit)."""
        try:
            self.disconnect()
        finally:
            self._loop.stop()

    # ---------------------------------------------------------------- calls
    def _call(self, make_coro: Callable[[Any], Coroutine], timeout: float):
        link = self._link
        if link is None:
            raise RuntimeError("PLC not connected")
        try:
            return self._loop.run(make_coro(link), timeout)
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            raise

    def send_verdict(self, nok: bool, timeout: float = 8.0) -> bool:
        """Returns True if the PLC acknowledged. Raises if not connected / comm error."""
        with self._lock:
            return bool(self._call(lambda l: l.send_verdict(bool(nok)), timeout))

    def status(self, timeout: float = 5.0) -> dict:
        return dict(self._call(lambda l: l.status(), timeout))

    def reset(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._call(lambda l: l.reset(), timeout)
