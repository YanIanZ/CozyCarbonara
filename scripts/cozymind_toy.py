"""Tiny causal decoder with a separate CozyMind bank and a LoRA control."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 17
    hidden_size: int = 16
    expert_width: int = 12
    expert_count: int = 4
    top_k: int = 1
    insertion: str = "post_ffn"

    def __post_init__(self):
        if not 1 <= self.top_k <= self.expert_count:
            raise ValueError("invalid expert budget")
        if self.insertion not in ("post_ffn", "parallel_ffn"):
            raise ValueError("unsupported insertion")


class ExpertBank(nn.Module):
    def __init__(self, d, m, experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(d, experts, bias=False)
        self.gate = nn.Parameter(torch.empty(experts, m, d))
        self.up = nn.Parameter(torch.empty(experts, m, d))
        self.down = nn.Parameter(torch.empty(experts, d, m))
        for group in (self.gate, self.up, self.down):
            for weight in group:
                nn.init.xavier_uniform_(weight)

    def forward(self, hidden):
        flat = hidden.reshape(-1, hidden.size(-1))
        probs = self.router(flat).softmax(dim=-1)
        ids = probs.argsort(dim=-1, descending=True, stable=True)[:, :self.top_k]
        picked = probs.gather(-1, ids)
        result = torch.zeros_like(flat)
        for expert in range(self.router.out_features):
            row, lane = (ids == expert).nonzero(as_tuple=True)
            selected = flat.index_select(0, row)
            projection = F.silu(F.linear(selected, self.gate[expert])) * F.linear(selected, self.up[expert])
            output = F.linear(projection, self.down[expert]) * picked[row, lane, None]
            result = result.index_add(0, row, output)
        counts = torch.bincount(ids.flatten(), minlength=self.router.out_features)
        frequency = counts.detach() / ids.numel()
        # Quadratic load-balance loss: punishes dominance more strongly than
        # the linear Switch form while keeping loss == 1.0 when routing is
        # uniform. frequency is detached, probs.mean(0) stays differentiable
        # toward the router weights.
        balance = self.router.out_features * (frequency ** 2 * probs.mean(0)).sum()
        return result.reshape_as(hidden), balance, counts


class ToyBase(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.embed = nn.Embedding(config.vocab, d)
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.attn_out = nn.Linear(d, d, bias=False)
        self.native = ExpertBank(d, config.expert_width, 3, 2)
        self.shared = nn.Sequential(nn.Linear(d, d, bias=False), nn.SiLU(), nn.Linear(d, d, bias=False))
        self.final = nn.Linear(d, config.vocab, bias=False)
        self.mix_logits = nn.Parameter(torch.tensor([0.1, -0.1, 0.2, 0.0]))
        self.inject_logits = nn.Parameter(torch.tensor([-0.2, 0.2, 0.1, 0.0]))

    def mix(self, streams):
        return (streams * self.mix_logits.softmax(0).view(4, 1)).sum(dim=-2)

    def inject(self, streams, logical):
        return streams + logical.unsqueeze(-2) * self.inject_logits.softmax(0).view(4, 1)

    def trunk(self, tokens, query_adapter=None):
        hidden = self.embed(tokens)
        streams = hidden.unsqueeze(-2).expand(-1, -1, 4, -1)
        query = self.query(hidden)
        if query_adapter is not None:
            query = query + query_adapter(hidden)
        scores = query @ self.key(hidden).transpose(-2, -1) / math.sqrt(hidden.size(-1))
        future = torch.ones(tokens.shape[-1], tokens.shape[-1], dtype=torch.bool, device=tokens.device).triu(1)
        attended = scores.masked_fill(future, -torch.inf).softmax(dim=-1) @ self.value(hidden)
        streams = self.inject(streams, self.attn_out(attended))
        before_ffn = self.mix(streams)
        routed, _, _ = self.native(before_ffn)
        return self.inject(streams, routed + self.shared(before_ffn)), before_ffn

    def forward(self, tokens):
        streams, _ = self.trunk(tokens)
        return self.final(self.mix(streams))


class CozyMind(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bank = ExpertBank(config.hidden_size, config.expert_width, config.expert_count, config.top_k)
        self.residual_logit = nn.Parameter(torch.tensor(-3.0))

    def forward(self, hidden):
        out, balance, counts = self.bank(hidden)
        return self.residual_logit.sigmoid() * out, balance, counts


class LoRA(nn.Module):
    def __init__(self, d, rank=2):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, d))
        self.b = nn.Parameter(torch.zeros(d, rank))
        nn.init.xavier_uniform_(self.a)

    def forward(self, hidden):
        return F.linear(F.linear(hidden, self.a), self.b)


class ToyCandidate(nn.Module):
    def __init__(self, base, config, method):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.config = config
        self.method = method
        if method == "cozymind":
            self.extension = CozyMind(config)
        elif method == "lora":
            self.extension = LoRA(config.hidden_size)
        else:
            raise ValueError("unsupported training method")

    @torch.no_grad()
    def initialize_from_native(self):
        if self.method != "cozymind":
            raise ValueError("copy initialization requires CozyMind")
        source = self.base.native
        target = self.extension.bank
        for key in ("gate", "up", "down", "router"):
            src, dst = getattr(source, key), getattr(target, key)
            if key == "router":
                src, dst = src.weight, dst.weight
            indices = torch.arange(len(dst), device=src.device) % len(src)
            dst.copy_(src.index_select(0, indices) + 0.005 * torch.randn_like(dst))

    def forward(self, tokens, enabled=True):
        if not enabled:
            return self.base(tokens), None, None
        adapter = self.extension if self.method == "lora" else None
        streams, before_ffn = self.base.trunk(tokens, adapter)
        balance = counts = None
        if self.method == "cozymind":
            anchor = before_ffn if self.config.insertion == "parallel_ffn" else self.base.mix(streams)
            residual, balance, counts = self.extension(anchor)
            streams = self.base.inject(streams, residual)
        return self.base.final(self.base.mix(streams)), balance, counts
