"""Theta's latent space as a differentiable parameterisation of selected GLiNER2.5 tensors.

``theta`` decodes latents into token windows and turns them back into a state dict on the
CPU with Python loops. That is fine for one reconstruction but too slow inside a training
loop. This module precomputes, once, where every weight of every selected tensor lives in
the stacked decoder output (window, token, slot), so that

    weights = base + decode(z)[index]          with  base = w0 - decode(z0)

is a single GPU gather. At z = z0 the weights equal w0 exactly, whatever Theta's
reconstruction error (the "anchored" parameterisation of Theta's train notebook).

Backpropagation through the frozen decoder uses manual checkpointing: the weights are
decoded without a graph, the extractor's loss gives d loss / d weights, those gradients are
scattered back into token layout, and the decoder is re-run chunk by chunk with a graph to
push them into z. Peak memory is one chunk of decoder activations, not all windows.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from theta import WeightSpacePipeline
from theta.tokenizer import PACK_MAX_ROW_WIDTH

TOKEN = 256  # weights per Theta token
WINDOW = 2048  # tokens per Theta window


def token_index(shapes: list[torch.Size]) -> tuple[list[torch.Tensor], int]:
    """Flat positions of every weight in Theta's stacked token layout.

    Mirrors ``ThetaTokenizer._slice_wide`` / ``_slice_packed``: tensors are flattened to
    (rows, cols) with rows = shape[0] (1 for vectors), each row is cut into ceil(cols/256)
    zero-padded tokens, and tensors with at most two columns are packed densely. Tokens of
    all tensors are concatenated in state-dict order; windows are consecutive runs of 2048.
    Returns one LongTensor per tensor (same shape as the tensor) and the total token count.
    """
    indices, offset = [], 0
    for shape in shapes:
        numel = math.prod(shape)
        rows = 1 if len(shape) <= 1 else shape[0]
        cols = numel // rows
        if cols <= PACK_MAX_ROW_WIDTH:
            idx = offset * TOKEN + torch.arange(numel)
            offset += math.ceil(numel / TOKEN)
        else:
            per_row = math.ceil(cols / TOKEN)
            r = torch.arange(rows)[:, None]
            k = torch.arange(cols)[None, :]
            idx = (offset + r * per_row + k // TOKEN) * TOKEN + k % TOKEN
            offset += rows * per_row
        indices.append(idx.reshape(shape))
    return indices, offset


@dataclass
class LatentStats:
    windows: int
    tokens: int
    weights: int
    latent_values: int
    reconstruction_rel_err: float  # ||dec(enc(w0)) - w0||^2 / ||w0||^2 over the selection


class ThetaLatentSpace:
    """Encode a set of named tensors with Theta and expose them as functions of latents."""

    def __init__(
        self,
        pipeline: WeightSpacePipeline,
        tensors: dict[str, torch.Tensor],
        device: str | torch.device = "cuda",
        chunk_windows: int = 8,
        precision: str = "fp32",
        description: torch.Tensor | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.ae = pipeline.model.autoencoder
        self.device = torch.device(device)
        self.chunk = chunk_windows
        if precision not in ("fp32", "tf32", "bf16"):
            raise ValueError(f"precision must be fp32, tf32 or bf16, not {precision!r}")
        self.precision = precision
        self.names = list(tensors)
        self.shapes = [tensors[n].shape for n in self.names]
        state = {n: tensors[n].detach().float().cpu() for n in self.names}

        windows = pipeline.prepare_state(state, description=description)
        self.positions = torch.stack([w.pos for w in windows]).to(self.device)
        self.mask = torch.stack([w.mask for w in windows]).to(self.device)
        self.target = torch.stack([w.tokens for w in windows]).float().to(self.device)
        # The description signal is constant per window; keep one row (B, 1, 512).
        self.signals = {
            "description": torch.stack([w.signals["description"][:1] for w in windows]).to(self.device),
            "lape": torch.stack([w.signals["lape"] for w in windows]).to(self.device),
        }

        flat_idx, n_tokens = token_index(self.shapes)
        assert n_tokens <= len(windows) * WINDOW
        self.index = [i.to(self.device) for i in flat_idx]
        # Self-check: gathering the tokenised originals must give back the tensors.
        flat_target = self.target.reshape(-1)
        for name, idx in zip(self.names, self.index):
            if not torch.equal(flat_target[idx].cpu(), state[name]):
                raise AssertionError(f"token index mismatch for {name}")

        with torch.no_grad():
            self.z0 = torch.stack(
                pipeline.model.encode(
                    [w.tokens for w in windows], [w.pos for w in windows],
                    signals=[w.signals for w in windows], batch_size=self.chunk,
                )
            ).float().to(self.device)
            decoded0 = self.decode(self.z0)
            self.w0 = {n: state[n].to(self.device) for n in self.names}
            dec0 = self.gather(decoded0)
            self.base = {n: self.w0[n] - dec0[n] for n in self.names}
            num = sum(((dec0[n] - self.w0[n]) ** 2).sum() for n in self.names)
            den = sum((self.w0[n] ** 2).sum() for n in self.names)
        self.stats = LatentStats(
            windows=len(windows), tokens=n_tokens,
            weights=sum(math.prod(s) for s in self.shapes),
            latent_values=self.z0.numel(), reconstruction_rel_err=float(num / den),
        )

    # ------------------------------------------------------------------ decoding
    @contextmanager
    def _precision(self):
        """fp32: exact. tf32: TF32 matmuls (about 9% error on small anchored updates for
        theta-200M). bf16: autocast (about 56%; only for absolute reconstruction)."""
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.precision == "tf32"
        try:
            if self.precision == "bf16":
                with torch.autocast(self.device.type, dtype=torch.bfloat16):
                    yield
            else:
                yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def decode_chunk(self, z: torch.Tensor, start: int) -> torch.Tensor:
        end = start + z.shape[0]
        signals = {name: self.signals[name][start:end] for name in self.ae._signal_names("decoder")}
        prepared = self.ae._prepare_signals(signals, "decoder", z.shape[0])
        with self._precision():
            out = self.ae.decoder(z, self.positions[start:end], self.ae._conditions("decoder", prepared))
        return out.float()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """All windows, (W, 2048, 256). Differentiable if z requires grad and grad is enabled."""
        return torch.cat([
            self.decode_chunk(z[s : s + self.chunk], s) for s in range(0, z.shape[0], self.chunk)
        ])

    def gather(self, decoded: torch.Tensor) -> dict[str, torch.Tensor]:
        flat = decoded.reshape(-1)
        return {n: flat[i] for n, i in zip(self.names, self.index)}

    def weights(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Anchored weights w0 + dec(z) - dec(z0), without an autograd graph."""
        with torch.no_grad():
            dec = self.gather(self.decode(z))
        return {n: self.base[n] + dec[n] for n in self.names}

    def reconstruct(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Plain decoded weights dec(z) (no anchoring), as Theta's pipeline would return."""
        with torch.no_grad():
            return self.gather(self.decode(z))

    def backward(self, z: torch.Tensor, weight_grads: dict[str, torch.Tensor]) -> None:
        """Accumulate d loss / d z into z.grad, given d loss / d weights."""
        flat = torch.zeros(self.target.numel(), device=self.device)
        for name, idx in zip(self.names, self.index):
            g = weight_grads.get(name)
            if g is not None:
                flat[idx.reshape(-1)] = g.reshape(-1).float()
        grad_tokens = flat.view_as(self.target)
        for s in range(0, z.shape[0], self.chunk):
            g = grad_tokens[s : s + self.chunk]
            if not g.any():
                continue
            with torch.enable_grad():
                out = self.decode_chunk(z[s : s + self.chunk], s)
                out.backward(g)

    # ------------------------------------------------------------------ refinement
    def refine(self, steps: int = 10, lr: float = 0.05) -> tuple[torch.Tensor, list[float]]:
        """Theta's latent refinement: Adam on z to minimise masked relative token error."""
        z = self.z0.clone().requires_grad_()
        opt = torch.optim.Adam([z], lr=lr)
        mask = self.mask.float()
        den = ((self.target ** 2) * mask).sum((1, 2)).clamp_min(1e-12)
        trace = []
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for s in range(0, z.shape[0], self.chunk):
                with torch.enable_grad():
                    out = self.decode_chunk(z[s : s + self.chunk], s)
                    err = (((out - self.target[s : s + self.chunk]) ** 2) * mask[s : s + self.chunk]).sum((1, 2))
                    loss = (err / den[s : s + self.chunk]).sum()
                    loss.backward()
                total += loss.item()
            trace.append(total / z.shape[0])
            opt.step()
        return z.detach(), trace
