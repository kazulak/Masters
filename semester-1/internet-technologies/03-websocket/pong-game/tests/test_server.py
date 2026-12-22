"""Two clients join one game over WebSocket and receive its state."""
import asyncio
import sys
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server  # noqa: E402


async def opcodes(ws, count: int) -> list[int]:
    return [(await asyncio.wait_for(ws.recv(), 2))[0] for _ in range(count)]


def test_two_players_join_and_receive_the_game_state():
    async def scenario():
        async with websockets.serve(server.handle_client, "127.0.0.1", 0) as srv:
            url = f"ws://127.0.0.1:{srv.sockets[0].getsockname()[1]}"
            async with websockets.connect(url) as a, websockets.connect(url) as b:
                await a.send(bytes([server.C2S_JOIN]) + b"alice")
                assert await opcodes(a, 1) == [server.S2C_WAITING_FOR_PLAYER]
                await b.send(bytes([server.C2S_JOIN]) + b"bob")
                assert await opcodes(b, 1) == [server.S2C_GAME_JOINED]
                for ws in (a, b):
                    received = await opcodes(ws, 3)
                    assert server.S2C_GAME_STARTED in received
                    assert server.S2C_GAME_STATE in received

    asyncio.run(scenario())
