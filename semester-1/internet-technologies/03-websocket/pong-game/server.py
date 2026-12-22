import asyncio
import websockets
import json
import random
import struct
import time
import logging
from typing import Dict, List, Optional

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BALL_SPEED = 2.0
PADDLE_SPEED = 10.0
CANVAS_WIDTH = 800
CANVAS_HEIGHT = 600
PADDLE_HEIGHT = 50
PADDLE_WIDTH = 10

# Binary message types
# Client -> server
C2S_JOIN = 1
C2S_INPUT = 2
# Server -> client
S2C_WAITING_FOR_PLAYER = 10
S2C_GAME_JOINED = 11
S2C_GAME_STARTED = 12
S2C_GAME_STATE = 13
S2C_ERROR_GAME_FULL = 14

class Player:
    def __init__(self, player_id: str, websocket, player_number: int):
        self.player_id = player_id
        self.websocket = websocket
        self.player_number = player_number  # 1 or 2
        self.connected = True
        self.last_seen = time.time()
    
    async def send_binary(self, data: bytes):
        """Sends binary data to the player."""
        if self.connected and self.websocket:
            try:
                await self.websocket.send(data)
            except websockets.exceptions.ConnectionClosed:
                self.connected = False

class Game:
    def __init__(self, game_id: int):
        self.id = game_id
        self.players: Dict[str, Player] = {}  # player_id -> Player
        self.created_at = time.time()
        self.last_update = time.time()
        self.running = False
        self.task = None
        
        # Game state
        self.state = {
            "ball_x": CANVAS_WIDTH / 2,
            "ball_y": CANVAS_HEIGHT / 2,
            "paddle1_y": (CANVAS_HEIGHT - PADDLE_HEIGHT) / 2,
            "paddle2_y": (CANVAS_HEIGHT - PADDLE_HEIGHT) / 2,
            "score1": 0,
            "score2": 0,
            "ball_dx": BALL_SPEED if random.random() > 0.5 else -BALL_SPEED,
            "ball_dy": BALL_SPEED if random.random() > 0.5 else -BALL_SPEED
        }

    def add_player(self, player_id: str, websocket) -> int:
        """Adds a player to the game. Returns the player number (1 or 2)."""
        if player_id in self.players:
            # A returning player: update the connection
            self.players[player_id].websocket = websocket
            self.players[player_id].connected = True
            self.players[player_id].last_seen = time.time()
            logger.info(f"Player {player_id} reconnected to game {self.id}")
            return self.players[player_id].player_number
        else:
            # A new player
            player_number = len(self.players) + 1
            if player_number > 2:
                return None  # The game is full
            
            player = Player(player_id, websocket, player_number)
            self.players[player_id] = player
            logger.info(f"Player {player_id} joined game {self.id} as player {player_number}")
            return player_number

    def remove_player(self, player_id: str):
        """Marks the player as disconnected."""
        if player_id in self.players:
            self.players[player_id].connected = False
            logger.info(f"Player {player_id} disconnected from game {self.id}")

    def get_connected_players_count(self) -> int:
        """Returns the number of connected players."""
        return sum(1 for p in self.players.values() if p.connected)

    def should_be_removed(self) -> bool:
        """Says whether the game should be removed (no players for a long time)."""
        if not self.players:
            return True
        
        # Remove the game when all players have been disconnected for over 5 minutes
        all_disconnected_time = 5 * 60  # 5 minutes
        current_time = time.time()
        
        for player in self.players.values():
            if player.connected or (current_time - player.last_seen) < all_disconnected_time:
                return False
        
        return True

    async def update_game_state(self):
        """Updates the game state (physics)."""
        # Move the ball
        self.state["ball_x"] += self.state["ball_dx"]
        self.state["ball_y"] += self.state["ball_dy"]

        # Bounce off the top and bottom walls
        if self.state["ball_y"] <= 5 or self.state["ball_y"] >= CANVAS_HEIGHT - 5:
            self.state["ball_dy"] *= -1

        # Keep the paddles on the board
        self.state["paddle1_y"] = max(0, min(CANVAS_HEIGHT - PADDLE_HEIGHT, self.state["paddle1_y"]))
        self.state["paddle2_y"] = max(0, min(CANVAS_HEIGHT - PADDLE_HEIGHT, self.state["paddle2_y"]))

        # Collisions with the paddles
        ball_left = self.state["ball_x"] - 5
        ball_right = self.state["ball_x"] + 5
        ball_top = self.state["ball_y"] - 5
        ball_bottom = self.state["ball_y"] + 5

        # Collision with the left paddle (player 1)
        if (ball_left <= PADDLE_WIDTH and 
            self.state["paddle1_y"] <= self.state["ball_y"] <= self.state["paddle1_y"] + PADDLE_HEIGHT and
            self.state["ball_dx"] < 0):
            self.state["ball_dx"] *= -1
            # Add "spin" depending on where the ball hits the paddle
            hit_pos = (self.state["ball_y"] - self.state["paddle1_y"]) / PADDLE_HEIGHT
            self.state["ball_dy"] += (hit_pos - 0.5) * 2

        # Collision with the right paddle (player 2)
        elif (ball_right >= CANVAS_WIDTH - PADDLE_WIDTH and 
              self.state["paddle2_y"] <= self.state["ball_y"] <= self.state["paddle2_y"] + PADDLE_HEIGHT and
              self.state["ball_dx"] > 0):
            self.state["ball_dx"] *= -1
            # Add "spin"
            hit_pos = (self.state["ball_y"] - self.state["paddle2_y"]) / PADDLE_HEIGHT
            self.state["ball_dy"] += (hit_pos - 0.5) * 2

        # Scoring
        if self.state["ball_x"] < 0:
            self.state["score2"] += 1
            await self.reset_ball()
        elif self.state["ball_x"] > CANVAS_WIDTH:
            self.state["score1"] += 1
            await self.reset_ball()

        self.last_update = time.time()

    async def reset_ball(self):
        """Puts the ball back in the middle after a point."""
        self.state["ball_x"] = CANVAS_WIDTH / 2
        self.state["ball_y"] = CANVAS_HEIGHT / 2
        self.state["ball_dx"] = BALL_SPEED if random.random() > 0.5 else -BALL_SPEED
        self.state["ball_dy"] = BALL_SPEED if random.random() > 0.5 else -BALL_SPEED
        
        # A short pause after a goal
        await asyncio.sleep(1)

    async def send_state_to_players(self):
        """Sends the game state to every connected player."""
        # Pack the game state into the binary format
        buffer = struct.pack("<Bffffhh",
                           S2C_GAME_STATE,
                           self.state["ball_x"], 
                           self.state["ball_y"],
                           self.state["paddle1_y"], 
                           self.state["paddle2_y"],
                           self.state["score1"], 
                           self.state["score2"])
        
        # Send it to every connected player
        for player in self.players.values():
            if player.connected:
                await player.send_binary(buffer)

    def handle_input(self, player_id: str, direction: str):
        """Handles input from a player."""
        if player_id not in self.players:
            return
        
        player = self.players[player_id]
        if not player.connected:
            return
        
        move_amount = PADDLE_SPEED if direction == "down" else -PADDLE_SPEED # up: 0, down: 1
        
        if player.player_number == 1:
            self.state["paddle1_y"] += move_amount
        elif player.player_number == 2:
            self.state["paddle2_y"] += move_amount
        
        player.last_seen = time.time()

class GameManager:
    def __init__(self):
        self.games: Dict[int, Game] = {}
        self.next_game_id = 1
        self.player_to_game: Dict[str, int] = {}  # player_id -> game_id
        
    def find_or_create_game(self, player_id: str) -> Game:
        """Finds a game for the player or creates a new one."""
        # Does the player already have a game?
        if player_id in self.player_to_game:
            game_id = self.player_to_game[player_id]
            if game_id in self.games:
                return self.games[game_id]
            else:
                # The game was removed: drop the mapping
                del self.player_to_game[player_id]
        
        # Find a game waiting for a player
        for game in self.games.values():
            if len(game.players) < 2:
                return game
        
        # Create a new game
        game = Game(self.next_game_id)
        self.games[self.next_game_id] = game
        self.next_game_id += 1
        logger.info(f"Created new game {game.id}")
        return game

    async def add_player_to_game(self, player_id: str, websocket) -> Game:
        """Adds the player to a game."""
        game = self.find_or_create_game(player_id)
        player_number = game.add_player(player_id, websocket)
        
        if player_number is None:
            return None  # The game is full
        
        self.player_to_game[player_id] = game.id
        
        # Tell the player they joined
        if player_id in game.players and len(game.players) == 1:
            # Player 1, waiting for an opponent
            msg = struct.pack("<Bh", S2C_WAITING_FOR_PLAYER, game.id)
            await game.players[player_id].send_binary(msg)
        else:
            # Player 2 joined
            msg = struct.pack("<BhB", S2C_GAME_JOINED, game.id, player_number)
            await game.players[player_id].send_binary(msg)
        
        # With 2 players and the game not running yet, start it:
        # the second player to join starts the game.
        if len(game.players) == 2 and not game.running:
            await self.start_game(game)
        
        return game

    async def start_game(self, game: Game):
        """Starts the game loop."""
        if game.running:
            return
        
        game.running = True
        # Tell both players the game has started
        msg = struct.pack("<B", S2C_GAME_STARTED)
        for player in game.players.values():
            if player.connected:
                await player.send_binary(msg)
        
        async def game_loop():
            try:
                while game.running and game.get_connected_players_count() > 0:
                    await game.update_game_state()
                    await game.send_state_to_players()
                    await asyncio.sleep(1/60)  # 60 FPS
            except Exception as e:
                logger.error(f"Error in game loop for game {game.id}: {e}")
            finally:
                game.running = False
                logger.info(f"Game {game.id} stopped")
        
        game.task = asyncio.create_task(game_loop())

    def remove_player(self, player_id: str):
        """Removes the player from the game."""
        if player_id in self.player_to_game:
            game_id = self.player_to_game[player_id]
            if game_id in self.games:
                self.games[game_id].remove_player(player_id)

    async def cleanup_old_games(self):
        """Removes old, inactive games."""
        games_to_remove = []
        for game_id, game in self.games.items():
            if game.should_be_removed():
                games_to_remove.append(game_id)
                if game.task and not game.task.done():
                    game.task.cancel()
        
        for game_id in games_to_remove:
            del self.games[game_id]
            # Drop the players' mappings
            players_to_remove = [pid for pid, gid in self.player_to_game.items() if gid == game_id]
            for player_id in players_to_remove:
                del self.player_to_game[player_id]
            logger.info(f"Removed old game {game_id}")

# The global game manager
game_manager = GameManager()

async def handle_client(websocket):  # websockets 14+ passes only the connection
    """Handles a client's WebSocket connection."""
    player_id = None
    game = None
    try:
        async for message in websocket:
            if not isinstance(message, bytes) or len(message) == 0:
                continue

            opcode = message[0]

            if opcode == C2S_JOIN:
                if player_id is not None: # The player tries to join again on the same connection
                    continue
                
                try:
                    # The rest of the message is the player_id
                    pid = message[1:].decode('utf-8')
                    game = await game_manager.add_player_to_game(pid, websocket)
                    if game is None:
                        # The game is full
                        await websocket.send(struct.pack("<B", S2C_ERROR_GAME_FULL))
                        break
                    else:
                        player_id = pid # Joined: remember the player_id for this connection
                except UnicodeDecodeError:
                    logger.warning("Received an invalid 'join' message.")
                    break

            elif opcode == C2S_INPUT:
                if player_id is None or len(message) != 2: # Must join first
                    continue
                
                # Unpack the direction (0: up, 1: down)
                _, direction_code = struct.unpack("<BB", message)
                direction = "down" if direction_code == 1 else "up"

                if game:
                    game.handle_input(player_id, direction)
    
    except websockets.exceptions.ConnectionClosed:
        pass
    except Exception as e:
        logger.error(f"Error handling client {player_id}: {e}")
    finally:
        if player_id:
            game_manager.remove_player(player_id)

async def cleanup_task():
    """Periodically removes old games."""
    while True:
        await asyncio.sleep(60)  # Every minute
        await game_manager.cleanup_old_games()

async def main():
    """The server's main function."""
    logger.info("Starting Pong server on localhost:8765")
    
    # Start the WebSocket server
    server = await websockets.serve(handle_client, "localhost", 8765)
    
    # Start the cleanup task
    cleanup = asyncio.create_task(cleanup_task())
    
    try:
        await server.wait_closed()
    except KeyboardInterrupt:
        logger.info("Shutting down server...")
    finally:
        cleanup.cancel()
        server.close()

if __name__ == "__main__":
    asyncio.run(main())