# Pong over WebSocket

## How to run it

```bash
pip install -r requirements.txt
python server.py
```

Open `index.html` in a browser (Firefox or Chrome), then open it again in a second tab or browser
to play as the second player. Both players move their paddle with ↑ and ↓.

```bash
python -m pytest    # two clients join a game and receive its state
```

## How it works

- **Server:**
  - pairs players into games
  - updates the game state (ball, paddles, score) in a loop at 60 frames per second
  - sends that state to both clients as binary WebSocket messages
- **Client:**
  - connects, joins a game by sending its `playerId`
  - draws each state it receives on a `<canvas>`
  - sends paddle moves (up or down) to the server as keys are pressed

## Features

- **Two-way, real-time messages:** WebSocket carries both directions on one connection.
- **Several games at once:** the server runs many games in parallel.
- **Small messages:** the binary format is much smaller than JSON.
- **Rejoining after a reload:** each tab keeps its `playerId` in `sessionStorage`, so a player who
  reloads the page returns to the same game, and a second tab joins as the second player.
