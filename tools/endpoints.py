"""List the security modes and login types the CODESYS OPC UA server accepts."""
import asyncio
from asyncua import Client


async def main():
    c = Client("opc.tcp://localhost:4840")
    for ep in await c.connect_and_get_server_endpoints():
        print("Policy :", ep.SecurityPolicyUri.split("#")[-1], "| Mode:", ep.SecurityMode.name)
        for tok in ep.UserIdentityTokens:
            print("    login:", tok.TokenType.name, "| token policy:",
                  (tok.SecurityPolicyUri or "same").split("#")[-1])


asyncio.run(main())
