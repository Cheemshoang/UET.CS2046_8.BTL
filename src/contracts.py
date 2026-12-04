import random
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

PlacementMove = tuple[int, int]
StepMove = tuple[int, int, int, int]
Move = PlacementMove | StepMove


@dataclass(frozen=True)
class State:
    """Immutable snapshot of a board game state."""

    board: tuple[int, ...]
    to_move: int = 1
    last_move: Move | None = None
    halfmove_clock: int = 0
    zobrist: int = 0
    history: tuple[int, ...] = ()


@dataclass(frozen=True)
class Decision:
    """Move selected by a strategy for a single turn, along with JSON-serializable search metrics."""

    move: Move
    metrics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class GameProtocol(Protocol):
    """Protocol that every board game engine (ConnectN, Xiangqi, or custom games) must implement."""

    name: str

    def initial_state(self) -> State:
        """Return the starting state of the game."""
        ...

    def legal_moves(self, state: State) -> list[Move]:
        """Return all legal moves from `state` (empty list if `state` is terminal)."""
        ...

    def outcome(self, state: State) -> int | None:
        """Return `1` or `-1` for a winner, `0` for a draw, or `None` if the game is still ongoing."""
        ...

    def apply_move(self, state: State, move: Move) -> State:
        """Validate and apply `move` to `state`, returning a new `State` with `to_move` flipped."""
        ...

    def winning_line(self, state: State) -> list[PlacementMove]:
        """Return coordinates of the winning line if applicable, otherwise an empty list."""
        ...


@runtime_checkable
class StrategyProtocol(Protocol):
    """Protocol that every AI bot strategy must implement for autocomplete and type checking."""

    game: GameProtocol

    def __init__(self, game: GameProtocol, **params: Any) -> None:
        """Initialize the strategy with a `game` engine instance and optional hyperparameters."""
        ...

    def select_move(
        self,
        state: State,
        legal_moves: Sequence[Move],
        budget: dict[str, Any],
        rng: random.Random,
    ) -> Decision:
        """Choose one legal move from `legal_moves` within `budget` using the provided seeded `rng`."""
        ...


Game = GameProtocol
Strategy = StrategyProtocol
