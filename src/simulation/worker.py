import multiprocessing
import random

from src.simulation.config import strategy_class


def _serve(connection, game, player):
    try:
        strategy = strategy_class(player["strategy"])(game=game, **player.get("params", {}))
        while True:
            request = connection.recv()
            if request is None:
                break
            state, legal_moves, seed = request
            decision = strategy.select_move(state, legal_moves, player.get("budget", {}), random.Random(seed))
            connection.send((True, decision))
    except Exception as error:
        try:
            connection.send((False, f"{type(error).__name__}: {error}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class BotWorker:
    def __init__(self, game, player):
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, game, player), daemon=True)
        self.process.start()
        child.close()
        self.timeout = player.get("budget", {}).get("timeout_seconds", 10)

    def decide(self, state, legal_moves, seed):
        try:
            self.connection.send((state, legal_moves, seed))
            if not self.connection.poll(self.timeout):
                raise TimeoutError(f"Bot exceeded {self.timeout:g}s turn limit")
            success, value = self.connection.recv()
            if not success:
                raise RuntimeError(value)
            return value
        except TimeoutError:
            raise
        except (EOFError, BrokenPipeError, OSError) as error:
            raise RuntimeError("Bot worker disconnected") from error

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.connection.close()
        self.process.close()
