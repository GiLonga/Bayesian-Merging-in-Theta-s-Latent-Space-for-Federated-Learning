# theta-fed-merge: instructions for Claude Code

This repository implements the research proposal **"Bayesian Merging in Theta's Latent
Space for Federated Learning"** (`GiLonga/Bayesian-Merging-...-Federated-Learning`).
The idea: merge federated client models by a Bayesian product-of-Gaussians in the latent
space of **Theta** (a pretrained VAE over neural-network weights,
`github.com/weightspacelabs/theta`) rather than averaging raw weights. Read `README.md`
and the proposal before changing anything.

**Phase gate.** Everything is gated on the **round-trip control**: if Theta's
encode→decode loses too much accuracy on the benchmark model, the latent arms are
rethought *before* the federated loop is built. Do not build the federated harness until
`reports/go_no_go.md` says go.

## Ground rules

- **The GPUs are shared.** There is no GPU on the login node. Run all GPU work through
  SLURM (`slurm/gpu_job.sbatch`); never train or run inference in the foreground of a
  session. Follow progress in `logs/`.
- **SLURM.** Partitions: `GPU-a100, GPU-a100s, GPU-a40, GPU-l40s, GPU-rtx6000`. No
  `--account`/`--qos` needed on this cluster. Ask before using more than one GPU at once.
- **Environment.** micromamba env `theta` at
  `~/.local/share/mamba/envs/theta`. Activate in jobs by prepending its `bin/` to PATH
  (not `micromamba activate`, which contends on the cache lock under array jobs).
- **Code changes:** keep any tests passing. Commit on a branch and open a pull request;
  never push to `main`.
- **Never commit** `data/`, `runs/`, `logs/`, or checkpoints (`.gitignore` covers them).
  `reports/` and `configs/` are meant to be committed.
- **Report numbers only from files the runs wrote** (logs, `reports/*.md`, JSON summaries),
  and name the file each number comes from. The originals average ~77.7% top-1; Theta's
  reported reconstruction is 37.9–55.0% (200M–3B), 44.6–65.3% after 10 refinement steps.

## Theta API (verified from `main`, Dec 2026)

- `from theta import WeightSpacePipeline`
- `p = WeightSpacePipeline.from_pretrained("weightspacelabs/theta-200M").to("cuda")`
- `enc = p.encode(model)` → `EncodedModel(latents: list[torch.Tensor], state_dict)`.
  The latent is a **list of windows**; `len(enc.latents)` = #windows,
  `enc.latents[i].shape` = (tokens, latent_dim).
- `dec = p.decode(enc, lape=None, description=None)` → `DecodedModel(state_dict=...)`.
  `description` is an optional text embedding (Qwen3-Embedding-8B, needs `HF_TOKEN`); the
  round-trip control runs **without** it.
- **The VAE inference sampler returns the posterior mean only — no variance** (`model/
  sampler.py: NormalGaussianSampler`). So proposal arm **B2 (encoder variance) is not
  directly available**; rely on **B3 (latent Laplace)** per the proposal's fallback.

## Benchmark model (corrects the proposal's "small CNN" wording)

Theta's CIFAR-10 benchmark is a **ViT-small**, not a CNN:
`timm.create_model("vit_small_patch16_224", img_size=32, patch_size=4, num_classes=10)`.
Pretrained checkpoints live in the HF dataset `weightspacelabs/eval-zoo-vit-cifar10`
(e.g. `model_00`, `epoch=100`). The round-trip control loads these directly, so an exact
reference point exists; federated client models fine-tune this same architecture.

## Code map

- `scripts/probe_theta.py` — loads theta-200M, reports latent shape/dtype, #windows,
  per-window dim, bytes-per-round for full vs low-rank covariance, mean-only finding.
- `scripts/cifar_vit.py` — the benchmark ViT, eval-zoo loading, CIFAR-10 accuracy,
  Dirichlet client splitter, local fine-tuning.
- `scripts/round_trip.py` — the go/no-go control: no-refine / refine sweep, K=1 sanity
  check, 10-client α=0.1 round-trip loss distribution.
- `slurm/gpu_job.sbatch` — generic GPU wrapper: `sbatch slurm/gpu_job.sbatch <script.py> [args]`.
- `reports/` — `theta_probe.md`, `round_trip.md`, `go_no_go.md`.
