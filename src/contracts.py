from dataclasses import dataclass, field

Move = tuple[int, int]


@dataclass(frozen=True)
class State:
    board: tuple[int, ...]
    to_move: int = 1
    last_move: Move | None = None


@dataclass(frozen=True)
class Decision:
    move: Move
    metrics: dict = field(default_factory=dict)
