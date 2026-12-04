"""Dual-Head AlphaZero Policy-Value Residual Network in PyTorch.

Designed for portable FP32 inference on both training GPUs (e.g. RTX 3060) and
Turing inference laptops (e.g. GTX 1650 4GB VRAM, without bfloat16/Tensor Cores),
with automatic CUDA warmup and transparent CPU fallback.
"""

import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

# (in_channels, rows, cols, num_actions, channels, num_blocks)
RESNET_SPECS = {
    "tic_tac_toe": (4, 3, 3, 9, 32, 3),
    "gomoku": (4, 15, 15, 225, 64, 6),
    "xiangqi": (16, 10, 9, 8100, 64, 6),
}


def default_resnet_path(game_name: str) -> Path:
    short = "ttt" if game_name == "tic_tac_toe" else game_name
    return WEIGHTS_DIR / f"resnet_{short}.pt"


def move_to_action_id(game_name: str, move, to_move: int = 1) -> int:
    if game_name == "tic_tac_toe":
        return move[0] * 3 + move[1]
    if game_name == "gomoku":
        return move[0] * 15 + move[1]
    if game_name == "xiangqi":
        s_idx = move[0] * 9 + move[1]
        d_idx = move[2] * 9 + move[3]
        if to_move == -1:
            s_idx = 89 - s_idx
            d_idx = 89 - d_idx
        return s_idx * 90 + d_idx
    raise ValueError(f"Unsupported game: {game_name}")


def encode_state_planes(game_name: str, state) -> list[float]:
    """Encode board state from `state.to_move`'s perspective as a flat float list of shape (C * H * W)."""
    board = state.board
    p = state.to_move
    last = state.last_move

    if game_name in ("tic_tac_toe", "gomoku"):
        size = 3 if game_name == "tic_tac_toe" else 15
        area = size * size
        c0 = [1.0 if s == p else 0.0 for s in board]
        c1 = [1.0 if s == -p else 0.0 for s in board]
        c2 = [0.0] * area
        if last is not None and len(last) == 2:
            c2[last[0] * size + last[1]] = 1.0
        side_val = 1.0 if p == 1 else 0.0
        c3 = [side_val] * area
        return c0 + c1 + c2 + c3

    if game_name == "xiangqi":
        area = 90
        planes = [0.0] * (16 * area)
        for idx, sq in enumerate(board):
            if sq == 0:
                continue
            rel_idx = idx if p == 1 else (89 - idx)
            kind = abs(sq) - 1  # 0..6
            plane = kind if (sq * p > 0) else (7 + kind)
            planes[plane * area + rel_idx] = 1.0
        if last is not None and len(last) == 4:
            s_idx = last[0] * 9 + last[1]
            d_idx = last[2] * 9 + last[3]
            if p == -1:
                s_idx = 89 - s_idx
                d_idx = 89 - d_idx
            planes[14 * area + s_idx] = -1.0
            planes[14 * area + d_idx] = 1.0
        if p == 1:
            base15 = 15 * area
            for i in range(area):
                planes[base15 + i] = 1.0
        return planes

    raise ValueError(f"Unsupported game: {game_name}")


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + x, inplace=True)


class AlphaZeroResNet(nn.Module):
    """Dual-head Residual Convolutional Network outputting (policy_logits, value)."""

    def __init__(self, game_name: str):
        super().__init__()
        in_ch, rows, cols, num_actions, channels, num_blocks = RESNET_SPECS[game_name]
        self.game_name = game_name
        self.in_channels = in_ch
        self.rows = rows
        self.cols = cols
        self.num_actions = num_actions
        self.channels = channels
        self.num_blocks = num_blocks

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_blocks)])

        area = rows * cols
        if game_name == "xiangqi":
            # Factorized From-To Bilinear Policy Head over (90 x 90 = 8100) directed steps
            self.policy_src = nn.Conv2d(channels, 32, kernel_size=1)
            self.policy_dst = nn.Conv2d(channels, 32, kernel_size=1)
            self.policy_scale = 1.0 / math.sqrt(32.0)
        else:
            self.policy_conv = nn.Sequential(
                nn.Conv2d(channels, 2, kernel_size=1, bias=False),
                nn.BatchNorm2d(2),
                nn.ReLU(inplace=True),
            )
            self.policy_fc = nn.Linear(2 * area, num_actions)

        val_hidden = 64 if game_name == "tic_tac_toe" else 128
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
        )
        self.value_fc1 = nn.Linear(2 * area, val_hidden)
        self.value_fc2 = nn.Linear(val_hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.tower(self.stem(x))
        b = feat.shape[0]
        if self.game_name == "xiangqi":
            src = self.policy_src(feat).flatten(2).transpose(1, 2)  # (B, 90, 32)
            dst = self.policy_dst(feat).flatten(2)                  # (B, 32, 90)
            policy_logits = torch.bmm(src, dst).reshape(b, 8100) * self.policy_scale
        else:
            p = self.policy_conv(feat).flatten(1)
            policy_logits = self.policy_fc(p)

        v = self.value_conv(feat).flatten(1)
        v = F.relu(self.value_fc1(v), inplace=True)
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)
        return policy_logits, value


class ResNetEvaluator:
    """Portable FP32 GPU/CPU inference wrapper with automatic kernel warmup and batching."""

    def __init__(self, game_name: str, weights_path: str | Path | None = None, device: str | None = None):
        self.game_name = game_name
        in_ch, rows, cols, _, _, _ = RESNET_SPECS[game_name]
        self.shape = (in_ch, rows, cols)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cpu":
            torch.set_num_threads(1)

        self.model = AlphaZeroResNet(game_name)
        target = Path(weights_path) if weights_path is not None else default_resnet_path(game_name)
        self.has_trained_weights = target.is_file()
        if self.has_trained_weights:
            ckpt = torch.load(target, map_location="cpu", weights_only=True)
            state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            self.model.load_state_dict(state_dict)

        self.model.to(self.device, dtype=torch.float32)
        self.model.eval()

        # Warm up CUDA/CPU kernels once so the very first live move has zero cold-start lag
        with torch.no_grad():
            dummy = torch.zeros((1, in_ch, rows, cols), dtype=torch.float32, device=self.device)
            self.model(dummy)
            if self.device.type == "cuda":
                torch.cuda.synchronize()

    def evaluate_batch(self, states: list, legal_moves_list: list[list]) -> list[tuple[dict, float]]:
        """Evaluate a batch of nonterminal states in a single FP32 forward pass.

        Returns list of `(move_probs_dict, value_from_to_move_perspective)`.
        """
        if not states:
            return []
        in_ch, rows, cols = self.shape
        flat_batch = [encode_state_planes(self.game_name, st) for st in states]
        with torch.no_grad():
            x = torch.tensor(flat_batch, dtype=torch.float32, device=self.device).view(len(states), in_ch, rows, cols)
            logits_batch, values_batch = self.model(x)
            logits_cpu = logits_batch.cpu().tolist()
            values_cpu = values_batch.cpu().tolist()

        results = []
        for st, legal, logits, val in zip(states, legal_moves_list, logits_cpu, values_cpu):
            if not legal:
                results.append(({}, float(val)))
                continue
            raw = [logits[move_to_action_id(self.game_name, mv, st.to_move)] for mv in legal]
            max_l = max(raw)
            exps = [math.exp(r - max_l) for r in raw]
            denom = sum(exps) or 1.0
            probs = {mv: e / denom for mv, e in zip(legal, exps)}
            results.append((probs, float(val)))
        return results

    def evaluate_single(self, state, legal_moves: list) -> tuple[dict, float]:
        return self.evaluate_batch([state], [legal_moves])[0]


_LOADED_RESNET: dict[tuple[str, str, str], ResNetEvaluator] = {}


def get_resnet(game_name: str, weights_path: str | None = None, device: str | None = None) -> ResNetEvaluator:
    key = (game_name, str(weights_path or ""), str(device or "auto"))
    cached = _LOADED_RESNET.get(key)
    if cached is None:
        cached = ResNetEvaluator(game_name, weights_path=weights_path, device=device)
        _LOADED_RESNET[key] = cached
    return cached


def clear_resnet_cache():
    _LOADED_RESNET.clear()
