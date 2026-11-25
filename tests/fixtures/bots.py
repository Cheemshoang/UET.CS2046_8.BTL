import time

from src.contracts import Decision


class FirstMove:
    def __init__(self, game):
        pass

    def select_move(self, state, legal_moves, budget, rng):
        return Decision(legal_moves[0])


class IllegalMove(FirstMove):
    def select_move(self, *args):
        return Decision((-1, 0))


class Crash(FirstMove):
    def select_move(self, *args):
        raise RuntimeError("fixture crash")


class Slow(FirstMove):
    def select_move(self, *args):
        time.sleep(30)


class BadMetrics(FirstMove):
    def select_move(self, *args):
        return Decision((0, 0), {"nodes": float("nan")})


class WrongMetrics(FirstMove):
    def select_move(self, *args):
        return Decision((0, 0), {"nodes": "not a count"})


class WrongCandidates(FirstMove):
    def select_move(self, *args):
        return Decision((0, 0), {"candidates": {}})


class SlowInit(FirstMove):
    def __init__(self, game):
        time.sleep(0.2)


class InitCrash(FirstMove):
    def __init__(self, game):
        raise RuntimeError("fixture init crash")


class HungInit(FirstMove):
    def __init__(self, game):
        time.sleep(30)
