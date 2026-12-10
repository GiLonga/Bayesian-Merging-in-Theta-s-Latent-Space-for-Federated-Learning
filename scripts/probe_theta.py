"""Probe Theta's latent API (proposal checklist item 1: "Probe Theta").

Loads theta-200M, encodes the benchmark ViT, and records to reports/theta_probe.md:
  - latent structure: #windows, tokens per window, latent_dim, dtype, total elements;
  - whether the encoder exposes a variance (expected: no -- mean-only sampler);
  - communication cost per round for full vs. diagonal+low-rank covariance, and how
    that compares to sending raw weights (the proposal notes latents only beat weights
    if the latent is small).

Run via: sbatch slurm/gpu_job.sbatch scripts/probe_theta.py [--checkpoint theta-200M]
"""
from __future__ import annotations

import argparse
import datetime
import inspect
from pathlib import Path

import torch

import cifar_vit

REPORT = Path(__file__).resolve().parent.parent / "reports" / "theta_probe.md"


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="theta-200M")
    ap.add_argument("--eval-model", default="model_00")
    args = ap.parse_args()

    from theta import WeightSpacePipeline

    dev = cifar_vit.device()
    pipeline = WeightSpacePipeline.from_pretrained(
        f"weightspacelabs/{args.checkpoint}"
    ).to(dev)

    net = cifar_vit.load_eval_zoo_vit(args.eval_model)
    n_weights = sum(p.numel() for p in net.parameters())

    encoded = pipeline.encode(net)
    latents = encoded.latents  # list[Tensor]: per-window (tokens, latent_dim)

    n_windows = len(latents)
    tokens_per_window = [int(t.shape[0]) for t in latents]
    latent_dim = int(latents[0].shape[1])
    total_tokens = sum(tokens_per_window)
    total_latent_elems = sum(int(t.numel()) for t in latents)
    dtype = latents[0].dtype

    # Does the encoder expose a variance anywhere? Inspect the sampler module.
    sampler_src = ""
    has_variance = False
    try:
        sampler = pipeline.model.autoencoder.sampler
        sampler_src = inspect.getsource(type(sampler))
        has_variance = any(k in sampler_src.lower()
                           for k in ("logvar", "log_var", "fc_var", "sigma", "variance"))
    except Exception as exc:  # noqa: BLE001
        sampler_src = f"(could not introspect sampler: {exc})"

    # Communication cost. Treat each window's tokens*dim as a block of size d_blk;
    # full covariance over the whole latent is total^2/2, which is the pessimistic
    # case. Block-diagonal (per window) and diagonal+low-rank are the practical ones.
    d_total = total_latent_elems
    d_blk = tokens_per_window[0] * latent_dim  # per-window block dimension
    bytes_per_elem = 4  # float32 on the wire

    cost_weights = n_weights * bytes_per_elem
    cost_mean_only = d_total * bytes_per_elem
    cost_full = (d_total + d_total * (d_total + 1) // 2) * bytes_per_elem
    cost_blockdiag = (d_total + n_windows * (d_blk * (d_blk + 1) // 2)) * bytes_per_elem
    rank = 8
    cost_lowrank = (d_total * (rank + 2)) * bytes_per_elem

    lines = [
        "# Theta probe",
        "",
        f"_Generated {datetime.datetime.now():%Y-%m-%d %H:%M} · checkpoint "
        f"`weightspacelabs/{args.checkpoint}` · device `{dev}` · "
        f"eval model `{args.eval_model}`._",
        "",
        "## Latent structure",
        "",
        f"- Encoded model: benchmark ViT-small, **{n_weights:,} weights** "
        f"({human_bytes(cost_weights)} as float32).",
        f"- Latent is a **list of {n_windows} windows**.",
        f"- Tokens per window: min {min(tokens_per_window)}, max "
        f"{max(tokens_per_window)}, total **{total_tokens} tokens**.",
        f"- Latent dim per token: **{latent_dim}**.",
        f"- Total latent elements: **{total_latent_elems:,}** (dtype `{dtype}`).",
        f"- Per-window block dimension (tokens x dim): **{d_blk}**.",
        "",
        "## Encoder: mean vs. variance",
        "",
        f"- Encoder exposes a variance: **{'YES' if has_variance else 'NO'}**.",
        "- Sampler source:",
        "",
        "```python",
        sampler_src.strip(),
        "```",
        "",
        "> Consequence for the proposal: arm **B2 (encoder variance)** "
        + ("may be feasible." if has_variance
           else "is **not** directly available; rely on **B3 (latent Laplace)**."),
        "",
        "## Communication cost per client per round (float32)",
        "",
        "| What is sent | Numbers | Bytes | vs. raw weights |",
        "| --- | --- | --- | --- |",
        f"| Raw weights (FedAvg) | {n_weights:,} | {human_bytes(cost_weights)} | 1.00x |",
        f"| Latent mean only | {d_total:,} | {human_bytes(cost_mean_only)} | "
        f"{cost_mean_only / cost_weights:.2f}x |",
        f"| Mean + diag + rank-{rank} | ~{d_total * (rank + 2):,} | "
        f"{human_bytes(cost_lowrank)} | {cost_lowrank / cost_weights:.2f}x |",
        f"| Mean + block-diag (per window) | ~{cost_blockdiag // bytes_per_elem:,} | "
        f"{human_bytes(cost_blockdiag)} | {cost_blockdiag / cost_weights:.2f}x |",
        f"| Mean + FULL covariance | ~{cost_full // bytes_per_elem:,} | "
        f"{human_bytes(cost_full)} | {cost_full / cost_weights:.2f}x |",
        "",
        "> The latent only beats raw weights if its dimension is small. Read the "
        "'vs. raw weights' column: mean-only and low-rank are the viable regimes.",
    ]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"wrote {REPORT}")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
