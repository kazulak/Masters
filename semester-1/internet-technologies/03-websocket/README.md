# WebSocket

> Part of [Internet Technologies](../) · a full-duplex channel over HTTP, used for a two-player game

## Why it matters

HTTP is request-response: the server cannot speak first. Real-time applications (chat, games,
dashboards) need the server to push. WebSocket upgrades one HTTP connection into a long-lived,
two-way message channel that passes through ordinary proxies and ports.

## Core ideas

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as Server
    B->>S: GET /  Upgrade: websocket, Sec-WebSocket-Key
    S-->>B: 101 Switching Protocols, Sec-WebSocket-Accept
    B->>S: frame (key press)
    S-->>B: frame (game state, 60 times a second)
    S-->>B: frame ...
```

- The handshake is plain HTTP; the server proves it understood by hashing the client's key into
  `Sec-WebSocket-Accept`.
- After that, data travels in **frames**: text or binary, with ping/pong for liveness and a close
  handshake. Client-to-server frames are masked.
- The authoritative state lives on the server: clients send inputs, the server runs the simulation
  loop and broadcasts the state. That stops clients from disagreeing (or cheating).

## Hands-on

[`pong-game/`](pong-game/) is the semester project: Pong for two players in two browser tabs. Its
README (in Polish) has the details.

| File | What it is |
|---|---|
| `pong-game/server.py` | `websockets` server: pairs players, runs the game loop at 60 FPS, sends binary state |
| `pong-game/index.html` | canvas client: sends arrow keys, draws the state it receives |

```bash
pip install websockets
python pong-game/server.py
# open pong-game/index.html in two browser tabs
```

## Check yourself

1. Why does the server send binary frames rather than JSON? Measure the difference.
2. What happens to the game when one tab's network is slow? Where would you add interpolation?
3. When would Server-Sent Events be enough instead of WebSocket?

## Further reading

- RFC 6455, *The WebSocket Protocol*
- MDN, *Writing WebSocket client applications*
- G. Gambetta, *Fast-Paced Multiplayer* (gabrielgambetta.com), on client prediction
