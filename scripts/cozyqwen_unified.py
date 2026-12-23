"""U-M0/1. One toy causal decoder, no external base or adapter at inference."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file

from cozymind_toy import Config, CozyMind, ToyBase
from cozytrain import sha, tensor_index
from goal_retention import validator

SOURCE = "03cf748935e2f278955c78c75087edc93ff8e0a173550abec3d157ff421b40dd"
CAPS = ["integrated-moe", "anchor-v1", "hc-toy"]
RUNTIME = {"backend": "cozy-cpu-toy", "abi": 1, "requires": CAPS}


@dataclass(frozen=True)
class CozyQwenConfig(Config):
    model_type: str = "cozyqwen"
    architecture_version: int = 2
    profile: str = "toy"
    native_top_k: int = 2
    anchor: str = "cozy.anchor/v1"
    max_context: int = 64

    def __post_init__(self):
        validator("cozyqwen-config.v2").validate(asdict(self))


def authorized_position(tokens, span, current):
    # Both records are supplied by trusted runtime code, never parsed from model text.
    if not span or not current or current.get("status") != "active":
        return None
    if any(k not in current or span.get(k) != current[k] for k in ("goal_id", "revision", "source_turn")):
        return None
    i = span.get("position")
    if (span.get("role") != "user" or type(i) is not int or not 0 < i < len(tokens)
            or tokens[i - 1] != 15 or tokens[i] != current.get("goal_token")
            or tokens[i] not in range(6, 11) or 15 in tokens[i + 1:]):
        return None
    return i


def check_state(state, expected):
    if set(state) != set(expected):
        raise ValueError("missing or unexpected tensor keys")
    for name, tensor in state.items():
        if tensor.shape != expected[name].shape or tensor.dtype != torch.float32 or not tensor.isfinite().all():
            raise ValueError(f"bad tensor {name}")


class CozyQwenForCausalLM(ToyBase):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.cozymind = CozyMind(config)
        self.anchor = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    @classmethod
    def migrate(cls, source, seed):
        if sha(source.read_bytes()) != SOURCE:
            raise ValueError("source hash mismatch")
        torch.manual_seed(seed)
        model = cls(CozyQwenConfig())
        inherited = load_file(source)
        expected = {k: v for k, v in model.state_dict().items() if not added(k)}
        check_state(inherited, expected)
        model.load_state_dict({**model.state_dict(), **inherited}, strict=True)
        return model

    def forward(self, tokens, positions=None, *, bypass=False):
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= self.config.max_context:
            raise ValueError("invalid context")
        if bypass:
            return super().forward(tokens), None, None
        streams, _ = self.trunk(tokens)
        hidden = self.mix(streams)
        if positions is not None:
            if positions.shape != (len(tokens),) or (positions < 0).any() or (positions >= tokens.size(1)).any():
                raise ValueError("invalid conditioning positions")
            batch = torch.arange(len(tokens), device=tokens.device)
            context = self.anchor(self.embed(tokens[batch, positions]))
            allowed = torch.arange(tokens.size(1), device=tokens.device)[None, :] >= positions[:, None]
            hidden = hidden + allowed.unsqueeze(-1) * context[:, None]
        residual, balance, counts = self.cozymind(hidden)
        return self.final(self.mix(self.inject(streams, residual))), balance, counts

    def infer(self, tokens, span=None, current=None):
        if current and current.get("status") == "cancelled":
            raise InterruptedError("cancelled")
        i = authorized_position(tokens, span, current)
        return self(torch.tensor([tokens]), None if i is None else torch.tensor([i]))


def added(key):
    return key.startswith(("cozymind.", "anchor."))


def ledger(model):
    counts = {k: v.numel() for k, v in model.named_parameters()}
    return dict(base_primary=sum(n for k, n in counts.items() if not added(k)),
                added_primary=sum(n for k, n in counts.items() if added(k)), base_auxiliary=0, vision=0)


def layout():
    return dict(layers=1, expert_count=4, hidden_size=16, expert_width=12, top_k=1,
                insertion="post_ffn", enabled=True, mtp_coverage="not_applicable", vision_coverage="not_applicable",
                activation_policy="topk-full-softmax", bypass="skip-bank",
                expert_shapes=dict(gate=[4, 12, 16], up=[4, 12, 16], down=[4, 16, 12], router=[4, 16]))


def load_package(root: Path, expected_digest):
    manifest = root / "manifest.json"
    if sha(manifest.read_bytes()) != expected_digest:
        raise ValueError("manifest digest mismatch")
    data = json.loads(manifest.read_text())
    validator("model-manifest.v1").validate(data)
    config = root / "config.json"
    weights = root / "model.safetensors"
    tokenizer = root / "tokenizer.json"
    if any(p.is_symlink() or not p.is_file() or p.stat().st_size > 65536
           for p in (config, tokenizer, weights, manifest)):
        raise ValueError("invalid artifact file")
    if (data["model_id"] != "CozyQwen-Toy" or data["artifact_kind"] != "base"
            or data.get("release_stage") != "research" or data["training"]["status"] != "smoke"
            or data["parent_artifact"] is not None or data["runtime"] != RUNTIME or data["cozymind"] != layout()
            or data["dtype"] != "f32" or data["quant"] is not None
            or data["architecture"] != dict(id="cozyqwen", version=2, config_sha256=sha(config.read_bytes()))
            or data["tokenizer_sha256"] != sha(tokenizer.read_bytes()) or json.loads(tokenizer.read_text()) != list(range(17))
            or data["weights_sha256"] != sha(weights.read_bytes())
            or data["shards"] != [dict(file=weights.name, bytes=weights.stat().st_size, sha256=data["weights_sha256"])]):
        raise ValueError("incompatible package")
    validator("cozyqwen-config.v2").validate(json.loads(config.read_text()))
    model = CozyQwenForCausalLM(CozyQwenConfig(**json.loads(config.read_text())))
    state = load_file(weights)
    check_state(state, model.state_dict())
    if ledger(model) != data["parameter_ledger"] or tensor_index(state)[0] != data["tensor_index_sha256"]:
        raise ValueError("inventory mismatch")
    model.load_state_dict(state, strict=True)
    return model.eval()
