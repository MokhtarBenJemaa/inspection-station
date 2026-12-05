"""Tests of app/plc_bridge.py without a real PLC.

    python tests/test_plc_bridge.py

1. FakePlcLink (same public API, own heartbeat task): checks that the heartbeat keeps
   running between synchronous calls (like Streamlit reruns), verdicts, status, reset,
   connect failure, timeout, clean disconnect.
2. The REAL PlcLink (imported from $PLC_LINK_DIR or a sibling plc_link.py) against a
   small asyncua server that imitates GVL_Vision (ack = echo of xNewPart). Skipped if
   plc_link.py cannot be found.
"""

import asyncio
import os
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from plc_bridge import AsyncLoopThread, PlcBridge, import_plc_link_class  # noqa: E402


class FakePlcLink:
    def __init__(self, url="opc.tcp://x", user=None, password=None, secure=False, fail=False, slow=0.0):
        self.url, self.fail, self.slow = url, fail, slow
        self.beats = 0
        self.counts = {"iCountOK": 0, "iCountNOK": 0}
        self._hb = None
        self._lock = asyncio.Lock()
        self.loop_thread = None

    async def connect(self):
        if self.fail:
            raise ConnectionRefusedError("fake refuse")
        self.loop_thread = threading.current_thread()
        self._hb = asyncio.create_task(self._heartbeat())

    async def _heartbeat(self):
        while True:
            self.beats += 1
            await asyncio.sleep(0.05)

    async def disconnect(self):
        if self._hb:
            self._hb.cancel()
            try:
                await self._hb
            except asyncio.CancelledError:
                pass

    async def send_verdict(self, nok):
        async with self._lock:
            await asyncio.sleep(self.slow)
            self.counts["iCountNOK" if nok else "iCountOK"] += 1
            return True

    async def reset(self):
        self.counts = {k: 0 for k in self.counts}

    async def status(self):
        return {"xVisionFault": False, **self.counts, "iCountFailSafe": 0, "iQueueLen": 0, "iPending": 0}


def test_fake():
    made = []

    def factory(**kw):
        made.append(FakePlcLink(**kw))
        return made[-1]

    b = PlcBridge(link_factory=factory)
    assert not b.connected
    b.connect("opc.tcp://fake:4840", "admin", "pw", True)
    link = made[-1]
    assert b.connected and link.loop_thread is not threading.main_thread()
    n0 = link.beats
    time.sleep(0.5)                       # "between reruns": nothing submitted
    assert link.beats - n0 >= 5, f"heartbeat stalled ({link.beats - n0})"
    assert b.send_verdict(True) is True and b.send_verdict(False) is True
    st = b.status()
    assert st["iCountNOK"] == 1 and st["iCountOK"] == 1, st
    # concurrent verdicts from several threads (Streamlit sessions) are serialised
    ths = [threading.Thread(target=b.send_verdict, args=(i % 2 == 0,)) for i in range(10)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert b.status()["iCountOK"] + b.status()["iCountNOK"] == 12
    b.reset()
    assert b.status()["iCountOK"] == 0
    # timeout path
    link.slow = 1.0
    try:
        b.send_verdict(True, timeout=0.2)
        raise AssertionError("expected TimeoutError")
    except TimeoutError:
        pass
    link.slow = 0.0
    # reconnect replaces the link and stops the old heartbeat
    b.connect("opc.tcp://fake2:4840")
    old_beats = link.beats
    time.sleep(0.2)
    assert link.beats == old_beats, "old heartbeat still running after reconnect"
    b.disconnect()
    assert not b.connected
    try:
        b.status()
        raise AssertionError("expected RuntimeError when disconnected")
    except RuntimeError:
        pass
    # failing connect
    b2 = PlcBridge(link_factory=lambda **kw: FakePlcLink(fail=True, **kw))
    try:
        b2.connect("opc.tcp://nowhere")
        raise AssertionError("expected failure")
    except ConnectionRefusedError:
        assert not b2.connected and "fake refuse" in b2.last_error
    b.close()
    b2.close()
    assert not b._loop.alive
    print("fake PlcLink tests: OK")


def test_loop_thread_reentrancy():
    lt = AsyncLoopThread()

    async def inner():
        return lt.run(asyncio.sleep(0))   # would deadlock without the guard

    try:
        lt.run(inner(), timeout=2)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    lt.stop()
    print("loop re-entrancy guard: OK")


# ------------------------------------------------ real PlcLink vs fake OPC UA server
async def _fake_codesys(port, ready: threading.Event, stop: threading.Event):
    from asyncua import Server, ua
    srv = Server()
    await srv.init()
    srv.set_endpoint(f"opc.tcp://127.0.0.1:{port}/")
    srv.set_security_policy([ua.SecurityPolicyType.NoSecurity])
    idx = await srv.register_namespace("urn:fake:codesys")
    app = await srv.nodes.objects.add_object(idx, "Application")
    gvl = await app.add_object(idx, "GVL_Vision")
    v = {}
    for n in ["xNewPart", "xVerdictNOK", "xHeartbeat", "xReset", "xAck", "xVisionFault"]:
        v[n] = await gvl.add_variable(idx, n, False, ua.VariantType.Boolean)
        await v[n].set_writable()
    for n in ["iCountOK", "iCountNOK", "iCountFailSafe", "iQueueLen", "iPending"]:
        v[n] = await gvl.add_variable(idx, n, 0, ua.VariantType.Int16)
    async with srv:
        ready.set()
        last_hb, last_change, prev_new = None, time.monotonic(), False
        while not stop.is_set():
            hb = await v["xHeartbeat"].read_value()
            if hb != last_hb:
                last_hb, last_change = hb, time.monotonic()
            await v["xVisionFault"].write_value(time.monotonic() - last_change > 2.0)
            new = await v["xNewPart"].read_value()
            if new and not prev_new:
                key = "iCountNOK" if await v["xVerdictNOK"].read_value() else "iCountOK"
                await v[key].write_value(ua.Variant(await v[key].read_value() + 1, ua.VariantType.Int16))
            await v["xAck"].write_value(new)
            prev_new = new
            if await v["xReset"].read_value():
                for k in ["iCountOK", "iCountNOK"]:
                    await v[k].write_value(ua.Variant(0, ua.VariantType.Int16))
            await asyncio.sleep(0.01)


def test_real_plclink():
    try:
        import_plc_link_class()
    except ImportError as e:
        print("real PlcLink test SKIPPED:", e)
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ready, stop = threading.Event(), threading.Event()
    th = threading.Thread(target=lambda: asyncio.run(_fake_codesys(port, ready, stop)), daemon=True)
    th.start()
    assert ready.wait(15), "fake server did not start"
    b = PlcBridge()
    b.connect(f"opc.tcp://127.0.0.1:{port}/", secure=False)
    time.sleep(1.0)   # heartbeat must keep the fault bit low with no calls in between
    st = b.status()
    assert st["xVisionFault"] is False, st
    assert b.send_verdict(True) is True
    assert b.send_verdict(False) is True
    time.sleep(2.5)   # idle like a Streamlit app between clicks
    st = b.status()
    assert st["iCountNOK"] == 1 and st["iCountOK"] == 1 and st["xVisionFault"] is False, st
    b.reset()
    time.sleep(0.1)
    assert b.status()["iCountOK"] == 0
    b.close()
    stop.set()
    th.join(5)
    print("real PlcLink through PlcBridge vs fake OPC UA server: OK", st)


if __name__ == "__main__":
    test_fake()
    test_loop_thread_reentrancy()
    test_real_plclink()
    print("ALL PLC BRIDGE TESTS PASSED")
