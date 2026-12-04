"""PyTorch training model for SOTA NNUE using EmbeddingBag for ultra-fast sparse GPU batches."""

from array import array
from pathlib import Path
import torch
import torch.nn as nn

from src.neural.nnue import NNUEEvaluator, NNUE_SPECS, default_nnue_path


def _screlu(x: torch.Tensor) -> torch.Tensor:
    clamped = torch.clamp(x, 0.0, 1.0)
    return clamped * clamped


class TorchNNUE(nn.Module):
    def __init__(self, game_name: str):
        super().__init__()
        num_features, h1, num_buckets = NNUE_SPECS[game_name]
        self.game_name = game_name
        self.num_features = num_features
        self.h1 = h1
        self.num_buckets = num_buckets

        self.embed = nn.EmbeddingBag(num_features, h1, mode="sum", sparse=False)
        self.b1 = nn.Parameter(torch.full((h1,), 0.05))

        in_dim = 2 * h1
        self.fc1_list = nn.ModuleList([nn.Linear(in_dim, 32) for _ in range(num_buckets)])
        self.fc2_list = nn.ModuleList([nn.Linear(32, 32) for _ in range(num_buckets)])
        self.fc3_list = nn.ModuleList([nn.Linear(32, 1) for _ in range(num_buckets)])

        nn.init.normal_(self.embed.weight, mean=0.0, std=0.008)
        for b in range(num_buckets):
            nn.init.kaiming_normal_(self.fc1_list[b].weight, nonlinearity="relu")
            nn.init.constant_(self.fc1_list[b].bias, 0.05)
            nn.init.kaiming_normal_(self.fc2_list[b].weight, nonlinearity="relu")
            nn.init.constant_(self.fc2_list[b].bias, 0.05)
            nn.init.normal_(self.fc3_list[b].weight, mean=0.0, std=0.08)
            nn.init.zeros_(self.fc3_list[b].bias)

    def forward(
        self,
        us_indices: torch.Tensor,
        us_offsets: torch.Tensor,
        them_indices: torch.Tensor,
        them_offsets: torch.Tensor,
        buckets: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = us_offsets.shape[0]
        device = self.b1.device

        if us_indices.numel() == 0:
            acc_us = self.b1.unsqueeze(0).expand(batch_size, -1)
        else:
            acc_us = self.embed(us_indices, us_offsets) + self.b1

        if them_indices.numel() == 0:
            acc_them = self.b1.unsqueeze(0).expand(batch_size, -1)
        else:
            acc_them = self.embed(them_indices, them_offsets) + self.b1

        z0 = torch.cat([_screlu(acc_us), _screlu(acc_them)], dim=1)

        if self.num_buckets == 1:
            h1 = _screlu(self.fc1_list[0](z0))
            h2 = _screlu(self.fc2_list[0](h1))
            return torch.tanh(self.fc3_list[0](h2)).squeeze(-1)

        out = torch.empty(batch_size, dtype=z0.dtype, device=device)
        for b in range(self.num_buckets):
            mask = buckets == b
            if mask.any():
                zb = z0[mask]
                h1 = _screlu(self.fc1_list[b](zb))
                h2 = _screlu(self.fc2_list[b](h1))
                out[mask] = torch.tanh(self.fc3_list[b](h2)).squeeze(-1)
        return out

    @classmethod
    def from_evaluator(cls, evaluator: NNUEEvaluator) -> "TorchNNUE":
        model = cls(evaluator.game_name)
        with torch.no_grad():
            w1_t = torch.tensor(evaluator.w1, dtype=torch.float32).view(evaluator.num_features, evaluator.h1)
            model.embed.weight.copy_(w1_t)
            model.b1.copy_(torch.tensor(evaluator.b1, dtype=torch.float32))
            for b, head in enumerate(evaluator.heads):
                model.fc1_list[b].weight.copy_(torch.tensor(head["w2"], dtype=torch.float32))
                model.fc1_list[b].bias.copy_(torch.tensor(head["b2"], dtype=torch.float32))
                model.fc2_list[b].weight.copy_(torch.tensor(head["w3"], dtype=torch.float32))
                model.fc2_list[b].bias.copy_(torch.tensor(head["b3"], dtype=torch.float32))
                model.fc3_list[b].weight.copy_(torch.tensor(head["w4"], dtype=torch.float32).unsqueeze(0))
                model.fc3_list[b].bias.fill_(float(head["b4"]))
        return model

    def to_evaluator(self) -> NNUEEvaluator:
        with torch.no_grad():
            w1_flat = array("f", self.embed.weight.detach().cpu().reshape(-1).tolist())
            b1_list = self.b1.detach().cpu().tolist()
            heads = []
            for b in range(self.num_buckets):
                heads.append({
                    "w2": self.fc1_list[b].weight.detach().cpu().tolist(),
                    "b2": self.fc1_list[b].bias.detach().cpu().tolist(),
                    "w3": self.fc2_list[b].weight.detach().cpu().tolist(),
                    "b3": self.fc2_list[b].bias.detach().cpu().tolist(),
                    "w4": self.fc3_list[b].weight.detach().cpu().squeeze(0).tolist(),
                    "b4": float(self.fc3_list[b].bias.detach().cpu().item()),
                })
        return NNUEEvaluator(self.game_name, self.num_features, self.h1, self.num_buckets, w1_flat, b1_list, heads)

    def export(self, path: Path | str | None = None) -> Path:
        ev = self.to_evaluator()
        return ev.save(path if path is not None else default_nnue_path(self.game_name))
