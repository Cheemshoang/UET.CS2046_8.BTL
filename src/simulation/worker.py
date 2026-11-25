import multiprocessing
import random
import time

from src.simulation.config import strategy_class


def _serve(connection, game, player):
    try:
        strategy = strategy_class(player["strategy"])(game=game, **player.get("params", {}))
        connection.send((True, None, 0))
        while True:
            request = connection.recv()
            if request is None:
                break
            state, legal_moves, seed = request
            rng = random.Random(seed)
            started = time.perf_counter()
            decision = strategy.select_move(state, legal_moves, player.get("budget", {}), rng)
            think_ms = (time.perf_counter() - started) * 1000
            connection.send((True, decision, think_ms))
    except Exception as error:
        try:
            connection.send((False, f"{type(error).__name__}: {error}", None))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class BotWorker:
    STARTUP_TIMEOUT = 10

    def __init__(self, game, player):
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, game, player), daemon=True)
        self.timeout = player.get("budget", {}).get("timeout_seconds", 10)
        started = time.perf_counter()
        try:
            self.process.start()
            child.close()
            if not self.connection.poll(self.STARTUP_TIMEOUT):
                raise TimeoutError("Bot initialization exceeded startup limit")
            ready, error, _ = self.connection.recv()
            if not ready:
                raise RuntimeError(error)
            self.startup_ms = (time.perf_counter() - started) * 1000
        except BaseException:
            child.close()
            self.close()
            raise

    def decide(self, state, legal_moves, seed):
        try:
            self.connection.send((state, legal_moves, seed))
            if not self.connection.poll(self.timeout):
                raise TimeoutError(f"Bot exceeded {self.timeout:g}s turn limit")
            success, value, think_ms = self.connection.recv()
            if not success:
                raise RuntimeError(value)
            return value, think_ms
        except TimeoutError:
            raise
        except (EOFError, BrokenPipeError, OSError) as error:
            raise RuntimeError("Bot worker disconnected") from error

    def close(self):
        exitcode = None
        if self.process.pid is not None:
            if self.process.is_alive():
                try:
                    self.connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
                self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.kill()
            self.process.join()
            exitcode = self.process.exitcode
        self.connection.close()
        self.process.close()
        return exitcode
