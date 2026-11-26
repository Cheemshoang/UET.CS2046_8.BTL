import multiprocessing
import random
import time

from src.simulation.config import strategy_class


def _serve(connection, game, player):
    try:
        strategy = strategy_class(player["strategy"])(game=game, **player.get("params", {}))
        connection.send(("ready", None))
        while True:
            request = connection.recv()
            if request is None:
                break
            state, legal_moves, seed = request
            t0 = time.perf_counter()
            decision = strategy.select_move(state, legal_moves, player.get("budget", {}), random.Random(seed))
            think_ms = round((time.perf_counter() - t0) * 1000, 3)
            connection.send((True, (decision, think_ms)))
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
        self.last_think_ms = 0.0
        self._startup_error = None
        startup_timeout = max(10.0, float(self.timeout))
        try:
            if not self.connection.poll(startup_timeout):
                self._startup_error = TimeoutError(f"Bot exceeded {startup_timeout:g}s startup limit")
            else:
                status, payload = self.connection.recv()
                if status != "ready":
                    self._startup_error = RuntimeError(payload)
        except (EOFError, BrokenPipeError, OSError) as error:
            self._startup_error = RuntimeError("Bot worker disconnected during startup")

    def decide(self, state, legal_moves, seed):
        if self._startup_error is not None:
            raise self._startup_error
        try:
            self.connection.send((state, legal_moves, seed))
            if not self.connection.poll(self.timeout):
                raise TimeoutError(f"Bot exceeded {self.timeout:g}s turn limit")
            success, value = self.connection.recv()
            if not success:
                raise RuntimeError(value)
            if isinstance(value, tuple) and len(value) == 2:
                decision, think_ms = value
                self.last_think_ms = float(think_ms)
                return decision
            self.last_think_ms = 0.0
            return value
        except TimeoutError:
            raise
        except (EOFError, BrokenPipeError, OSError) as error:
            raise RuntimeError("Bot worker disconnected") from error

    def close(self):
        if self.process.is_alive():
            try:
                self.connection.send(None)
                self.process.join(timeout=0.5)
            except (BrokenPipeError, EOFError, OSError):
                pass
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.connection.close()
        self.process.close()
