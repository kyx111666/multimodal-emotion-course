"""Small trainable heads over fixed tokens. All tensors stay on CPU."""

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from .data import ARMS, BRANCHES, K, class_weights


@dataclass(frozen=True)
class Budget:
    width: int = 256
    hidden: int = 2207
    matched: int = 3484
    epochs: int = 30


FULL = Budget()
SMOKE = Budget(width=8, hidden=12, matched=20, epochs=2)


def position(time, width):
    scale = 10000 ** (-torch.arange(0, width, 2) / width)
    phase = 2 * math.pi * time.clamp_min(0)[..., None] * scale
    return torch.stack([phase.sin(), phase.cos()], dim=-1).flatten(-2)


class Fusion(nn.Module):
    def __init__(self, dims, arm, seed, cfg=FULL, matched=False):
        super().__init__()
        if arm not in ARMS or (matched and arm != "AF"):
            raise ValueError("Invalid arm")
        torch.manual_seed(seed)
        d, h = cfg.width, cfg.hidden
        # Draw a common parent, keep only the requested blocks and columns.
        parent = {k: nn.Sequential(nn.Linear(dims[k], d), nn.LayerNorm(d)) for k in BRANCHES}
        hidden = nn.Linear(3 * d, h)
        output = nn.Linear(h, K)
        self.project = nn.ModuleDict({k: parent[k] for k in BRANCHES if k in arm})
        size = cfg.matched if matched else h
        self.hidden = nn.Linear(len(arm) * d, size)
        self.output = nn.Linear(size, K)
        with torch.no_grad():
            blocks = hidden.weight.split(d, dim=1)
            cols = [block for k, block in zip(BRANCHES, blocks) if k in arm]
            self.hidden.weight[:h].copy_(torch.cat(cols, 1))
            self.hidden.bias[:h].copy_(hidden.bias)
            self.output.weight[:, :h].copy_(output.weight)
            self.output.weight[:, h:].zero_()
            self.output.bias.copy_(output.bias)

    def encode(self, streams, rows):
        parts = []
        for name, layer in self.project.items():
            stream = streams[name].take(rows)
            value = layer(stream.x)
            pooled, _ = stream.pool(value + position(stream.time, value.shape[-1]))
            parts.append(pooled)
        return fn.gelu(self.hidden(torch.cat(parts, 1)))

    def forward(self, streams, rows):
        return self.output(self.encode(streams, rows))


class Additive(nn.Sequential):
    def __init__(self, dimension, width=256):
        super().__init__(nn.Linear(dimension, width), nn.GELU(), nn.Linear(width, K))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


class Cosine(nn.Linear):
    def forward(self, x):
        return 16 * fn.linear(fn.normalize(x), fn.normalize(self.weight)) + self.bias


def standardize(stream, train):
    raw, valid = stream.pool()
    fit = raw[train][valid[train]]
    if not len(fit):
        raise ValueError("Missing global features on fit side")
    z = (raw - fit.mean(0)) / fit.std(0, correction=0).clamp_min(1e-6)
    z[~valid] = 0
    return z.float()


def optimize(module, logits, y, train, seed, cfg, balanced=False):
    """Fixed endpoint. No validation labels, checkpoint selection or early stopping."""
    rng = np.random.default_rng(seed)
    freq = np.bincount(y[train], minlength=K)
    weight = torch.tensor(class_weights(y[train]), dtype=torch.float32)
    probability = None
    if balanced:
        weight.fill_(1)
        probability = 1 / freq[y[train]]
        probability /= probability.sum()
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.001, weight_decay=0.01)
    history = []
    module.train()
    for epoch in range(1, cfg.epochs + 1):
        rate = epoch / 3 if epoch <= 3 else (1 + math.cos(math.pi * (epoch - 4) / 26)) / 2
        for group in optimizer.param_groups:
            group["lr"] = 0.001 * rate
        if balanced:
            order = rng.choice(train, len(train), p=probability)
        else:
            generator = torch.Generator().manual_seed(seed + epoch)
            order = train[torch.randperm(len(train), generator=generator).numpy()]
        total = mass = 0.0
        for i in range(0, len(order), 32):
            batch = order[i : i + 32]
            target = torch.as_tensor(y[batch], dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = fn.cross_entropy(logits(batch), target, weight=weight)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            size = float(weight[target].sum())
            total += loss.item() * size
            mass += size
        history.append(total / mass)
    module.eval()
    return history


@torch.no_grad()
def collect(function, rows):
    return torch.cat([function(rows[i : i + 64]) for i in range(0, len(rows), 64)])


def fit_arm(data, arm, train, hold, seed, cfg, log, matched=False, balanced=False, extras=()):
    model = Fusion(data.dimensions, arm, seed, cfg, matched)

    def forward(rows):
        return model(data.streams, rows)

    name = "matched" if matched else "balanced" if balanced else arm
    log[name] = optimize(model, forward, data.y, train, seed, cfg, balanced)
    result = {name: collect(forward, hold).softmax(1).numpy()}
    if not extras:
        return result
    # Cache the fixed representation once. No gradients or updates to the base.
    model.requires_grad_(False)
    rows = np.concatenate([train, hold])
    hidden = torch.zeros((len(data.y), cfg.hidden))
    hidden[rows] = collect(lambda ix: model.encode(data.streams, ix), rows)
    base = model.output(hidden)
    for kind in extras:
        torch.manual_seed(seed)
        if kind == "direct":
            if arm != "AF":
                raise ValueError("Expected frozen AF")
            global_x = standardize(data.streams["G"], train)
            layer = Additive(global_x.shape[1], cfg.width)

            def readout(ix, head=layer, x=global_x):
                return base[ix] + head(x[ix])
        else:
            layer = {
                "copy": lambda: copy.deepcopy(model.output).requires_grad_(True),
                "linear": lambda: nn.Linear(cfg.hidden, K),
                "cosine": lambda: Cosine(cfg.hidden, K),
            }[kind]()

            def readout(ix, head=layer):
                return head(hidden[ix])

        key = kind if kind == "direct" else arm + "_" + kind
        log[key] = optimize(layer, readout, data.y, train, seed, cfg)
        result[key] = collect(readout, hold).softmax(1).numpy()
    return result
