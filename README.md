# theta-fed-merge

Implementation of the research proposal **"Bayesian Merging in Theta's Latent Space for
Federated Learning"**
([proposal repo](https://github.com/GiLonga/Bayesian-Merging-in-Theta-s-Latent-Space-for-Federated-Learning)).

**Goal.** Merge federated client models by a Bayesian product-of-Gaussians in the latent
space of [Theta](https://github.com/weightspacelabs/theta) — a pretrained VAE over neural
network weights — instead of averaging raw weights (FedAvg). Full-covariance Bayesian
aggregation is impractical over millions of raw weights but may be tractable in Theta's
compact latent, potentially giving better global models in fewer rounds under non-IID data.

## Status: Phase 1 — round-trip go/no-go

The whole project is gated on one question the proposal insists we answer first:

> **How much accuracy does Theta's encode→decode round trip lose on the benchmark model
> before any merging?** If it is too large, the latent arms are rethought before the
> federated loop is built.

Phase 1 delivers:
1. `scripts/probe_theta.py` → `reports/theta_probe.md` — latent shape/dtype, #windows,
   per-window dim, communication-cost estimate, and the encoder mean-vs-variance finding.
2. `scripts/cifar_cnn.py` — Theta's CIFAR-10 benchmark model (a **ViT-small**, not a CNN;
   checkpoints from HF dataset `weightspacelabs/eval-zoo-vit-cifar10`), accuracy eval,
   Dirichlet client splitter, local fine-tuning.
3. `scripts/round_trip.py` → `reports/round_trip.md` — encode→decode accuracy with and
   without refinement, the K=1 sanity check, and the 10-client α=0.1 loss distribution.
4. `reports/go_no_go.md` — continue-vs-rethink recommendation.

The federated harness (arms A1–A4, B1–B3, C) and the full 3α × 8-arm × 3-seed grid are
**out of scope until go/no-go passes**.

## Running

GPU work goes through SLURM (no GPU on the login node):

```bash
sbatch slurm/gpu_job.sbatch scripts/probe_theta.py
sbatch slurm/gpu_job.sbatch scripts/round_trip.py --refine-steps 0 10 20
```

Environment: micromamba env `theta` (`~/.local/share/mamba/envs/theta`), built from
`wsl-theta` + `datasets timm torchvision safetensors`. See `env/versions.txt`.

See [CLAUDE.md](CLAUDE.md) for the working conventions and the verified Theta API notes.
