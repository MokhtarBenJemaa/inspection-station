"""
plc_link.py - OPC UA link between the vision PC and the CODESYS soft PLC.

The PlcLink class is what the vision script (Phase 3) will import.
Run this file directly to test the PLC loop with the keyboard, no AI needed.

    pip install asyncua
    python plc_link.py                                   # anonymous, no security
    python plc_link.py --user admin --password secret     # runtime user
    python plc_link.py --user admin --password secret --secure

Keys:  O = good part   N = bad part   S = status   R = reset   Q = quit
"""

import argparse
import asyncio
import logging
import socket
import sys
from pathlib import Path

from asyncua import Client, ua

log = logging.getLogger("plc_link")

GVL_NAME = "GVL_Vision"
REQUIRED = ["xNewPart", "xVerdictNOK", "xHeartbeat", "xReset", "xAck", "xVisionFault"]
COUNTERS = ["iCountOK", "iCountNOK", "iCountFailSafe", "iQueueLen", "iPending"]


class PlcLink:
    """Handshake + heartbeat with GVL_Vision on the CODESYS OPC UA server."""

    def __init__(self, url="opc.tcp://localhost:4840", user=None, password=None,
                 secure=False, ack_timeout=2.0, heartbeat_period=0.5):
        self.url = url
        self.user = user
        self.password = password
        self.secure = secure
        self.ack_timeout = ack_timeout
        self.heartbeat_period = heartbeat_period
        self.client = None
        self.nodes = {}
        self._lock = asyncio.Lock()
        self._hb_task = None

    # ---------- connection ----------
    async def connect(self):
        self.client = Client(self.url, timeout=4)
        if self.user:
            self.client.set_user(self.user)
            self.client.set_password(self.password or "")
        if self.secure:
            await self._setup_security()
        await self.client.connect()
        log.info("Connected to %s", self.url)

        gvl = await self._find_node(GVL_NAME)
        if gvl is None:
            raise RuntimeError(
                f"{GVL_NAME} not found on the OPC UA server. Tick it in the Symbol "
                "Configuration, build, and log in again with download.")
        for child in await gvl.get_children():
            name = (await child.read_browse_name()).Name
            self.nodes[name] = child
        missing = [n for n in REQUIRED if n not in self.nodes]
        if missing:
            raise RuntimeError(f"Missing in {GVL_NAME}: {', '.join(missing)}")

        await self._write("xNewPart", False)
        await self._write("xReset", False)
        self._hb_task = asyncio.create_task(self._heartbeat())

    async def disconnect(self):
        if self._hb_task:
            self._hb_task.cancel()
            try:
                await self._hb_task
            except asyncio.CancelledError:
                pass
        if self.client:
            try:
                await self._write("xNewPart", False)
            except Exception:
                pass
            await self.client.disconnect()
            log.info("Disconnected")

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *exc):
        await self.disconnect()

    # ---------- public API ----------
    async def send_verdict(self, nok: bool) -> bool:
        """Tell the PLC a part was inspected. Returns True if the PLC acknowledged it."""
        async with self._lock:
            if await self._read("xVisionFault"):
                log.warning("PLC reports xVisionFault (heartbeat not seen yet?): request will be refused")
            await self._write("xVerdictNOK", bool(nok))   # verdict first,
            await self._write("xNewPart", True)            # then the request
            acked = await self._wait_for("xAck", True, self.ack_timeout)
            await self._write("xNewPart", False)
            await self._wait_for("xAck", False, self.ack_timeout)
            if not acked:
                log.error("No ack from the PLC (fault, FIFO full, or PLC not running)")
            return acked

    async def reset(self):
        async with self._lock:
            await self._write("xReset", True)
            await asyncio.sleep(0.2)
            await self._write("xReset", False)

    async def status(self) -> dict:
        out = {}
        for name in ["xVisionFault"] + COUNTERS:
            if name in self.nodes:
                out[name] = await self._read(name)
        return out

    # ---------- internals ----------
    async def _heartbeat(self):
        state = False
        while True:
            try:
                state = not state
                await self._write("xHeartbeat", state)
            except Exception as e:
                log.error("Heartbeat write failed: %s", e)
            await asyncio.sleep(self.heartbeat_period)

    async def _read(self, name):
        return await self.nodes[name].read_value()

    async def _write(self, name, value: bool):
        # CODESYS refuses writes that carry timestamps: send a bare DataValue
        dv = ua.DataValue(ua.Variant(value, ua.VariantType.Boolean))
        await self.nodes[name].write_attribute(ua.AttributeIds.Value, dv)

    async def _wait_for(self, name, expected, timeout):
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while loop.time() < end:
            if await self._read(name) == expected:
                return True
            await asyncio.sleep(0.02)
        return False

    async def _find_node(self, browse_name, max_nodes=3000):
        """Breadth-first search from Objects, skipping the big Server node."""
        queue = [self.client.nodes.objects]
        seen = 0
        while queue and seen < max_nodes:
            node = queue.pop(0)
            seen += 1
            try:
                children = await node.get_children()
            except Exception:
                continue
            for child in children:
                try:
                    name = (await child.read_browse_name()).Name
                except Exception:
                    continue
                if name == browse_name:
                    return child
                if name != "Server":
                    queue.append(child)
        return None

    async def _setup_security(self):
        """Use the strongest security policy the server actually offers."""
        from asyncua.crypto.cert_gen import setup_self_signed_certificate
        from asyncua.crypto import security_policies as sp
        from cryptography.x509.oid import ExtendedKeyUsageOID

        cert_dir = Path(__file__).resolve().parent / "certs"
        cert_dir.mkdir(exist_ok=True)
        key_file = cert_dir / "vision-plclink-key.pem"
        cert_file = cert_dir / "vision-plclink-cert.der"
        host = socket.gethostname()
        app_uri = f"urn:{host}:vision:plclink"
        await setup_self_signed_certificate(
            key_file, cert_file, app_uri, host,
            [ExtendedKeyUsageOID.CLIENT_AUTH],
            {"countryName": "TN", "organizationName": "INSAT", "commonName": "vision-plclink"},
        )

        # Strongest first. Only classes present in this asyncua version are used.
        wanted = [("Aes256Sha256RsaPss", "SecurityPolicyAes256Sha256RsaPss"),
                  ("Aes128Sha256RsaOaep", "SecurityPolicyAes128Sha256RsaOaep"),
                  ("Basic256Sha256", "SecurityPolicyBasic256Sha256")]
        probe = Client(self.url, timeout=4)
        endpoints = await probe.connect_and_get_server_endpoints()
        offered = {(ep.SecurityPolicyUri, ep.SecurityMode) for ep in endpoints}
        log.info("Server offers: %s",
                 sorted({(u.split("#")[-1], m.name) for u, m in offered}))

        for name, cls_name in wanted:
            cls = getattr(sp, cls_name, None)
            if cls is None:
                continue
            for mode in (ua.MessageSecurityMode.SignAndEncrypt, ua.MessageSecurityMode.Sign):
                if (cls.URI, mode) in offered:
                    self.client.application_uri = app_uri
                    await self.client.set_security(
                        cls, certificate=str(cert_file), private_key=str(key_file), mode=mode)
                    log.info("Security: %s, %s. If refused once, trust 'vision-plclink' "
                             "in CODESYS (Security Screen).", name, mode.name)
                    return
        raise RuntimeError(
            "The server offers no secure endpoint. In CODESYS: View > Security Screen > "
            "Devices > your PLC > create a certificate for 'OPC UA Server', then restart the PLC.")


# ---------------- keyboard test ----------------
async def read_key():
    """Return one lowercase key, without blocking the event loop."""
    if sys.platform == "win32":
        import msvcrt
        while not msvcrt.kbhit():
            await asyncio.sleep(0.05)
        return msvcrt.getwch().lower()
    line = await asyncio.to_thread(input, "> ")
    return (line.strip()[:1] or " ").lower()


async def keyboard_test(args):
    link = PlcLink(args.url, args.user, args.password, args.secure)
    async with link:
        print("Waiting 2.5 s for the PLC to see the heartbeat...")
        await asyncio.sleep(2.5)
        print("Ready.  O = good part   N = bad part   S = status   R = reset   Q = quit")
        while True:
            key = await read_key()
            if key == "q":
                break
            if key in ("o", "n"):
                nok = key == "n"
                ok = await link.send_verdict(nok)
                print(f"{'NOK' if nok else 'OK '} -> {'acknowledged' if ok else 'NOT acknowledged'}")
            elif key == "s":
                print(await link.status())
            elif key == "r":
                await link.reset()
                print("Counters and queue reset")


def main():
    p = argparse.ArgumentParser(description="Keyboard test of the CODESYS inspection loop")
    p.add_argument("--url", default="opc.tcp://localhost:4840")
    p.add_argument("--user")
    p.add_argument("--password")
    p.add_argument("--secure", action="store_true", help="Basic256Sha256 Sign&Encrypt")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("asyncua").setLevel(logging.WARNING)
    try:
        asyncio.run(keyboard_test(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
