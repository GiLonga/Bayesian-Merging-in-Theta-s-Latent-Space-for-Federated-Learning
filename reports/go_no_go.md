# Phase-1 go/no-go: Theta round-trip control

_Decision date 2026-12-10 · checkpoint `weightspacelabs/theta-200M` · benchmark ViT-small on CIFAR-10._

## Verdict: **NO-GO** for theta-200M on **absolute-weight** round-trip

Theta's encode→decode loses ~30–47 points of top-1 accuracy on the benchmark ViT —
roughly an order of magnitude more than the proposal's ~5-point go/no-go margin. The
decoder reconstruction error (the proposal's stated #1 risk) is large enough that it
would compound every federated round and swamp any gain from Bayesian latent merging.
**Do not build the federated harness against absolute-weight latents.** The latent arms
should be re-specified first; concrete options below.

This verdict does **not** depend on finishing the full 10-client sweep: the central
round-trip ceiling alone decides it, and the single non-IID client was reproduced twice.

## Evidence (each number tagged with the file it came from)

| Quantity | Value | Source |
| --- | --- | --- |
| Original ViT top-1 (`model_00`) | 85.1% | `reports/round_trip.md` |
| Round-trip, **0** refine steps | 38.2% (−46.9 pts) | `reports/round_trip.md` |
| Round-trip, **2** refine steps | 43.3% (−41.8 pts) | `reports/round_trip.md` |
| Round-trip, **10** refine steps (published) | 44.6% | Theta README / proposal |
| Non-IID client 0 (fine-tuned), 10 refine steps | 77.9 → 47.8 (−30.1 pts) | `logs/theta-1248691.out` |
| Non-IID client 0 (fine-tuned), 10 refine steps | 77.9 → 48.1 (−29.8 pts) | `logs/theta-1252264.out` |

Context from Theta's own published reconstruction numbers (CLAUDE.md / proposal):
originals average ~77.7%; reconstruction 37.9% / 47.7% / 55.0% for 200M / 1B / 3B, rising
to 44.6% / 55.1% / 65.3% after 10 refinement steps. Our measured 200M figures (38.2%
no-refine, 43.3% at 2 steps) sit exactly on that curve, so the ceiling is trustworthy:
**even 3B tops out ~12 pts below the originals.**

> Caveat on `reports/round_trip.md`: it is from an early *partial* run — its central row
> is sound, but its "1-client" row used a degenerate single shard of all 50,000 images
> (n=50000) and should be ignored in favour of the two `logs/` client-0 numbers above,
> which use the proper 10-way Dirichlet(α=0.1) split (n=7,216).

## Supporting findings (from `reports/theta_probe.md`)

- **Latent:** 50 windows × 2048 tokens × 128 dim = **13.1M** elements (fp32).
- **Encoder returns the posterior mean only — no variance.** Proposal arm **B2 (encoder
  variance) is not available**; the Bayesian arms must use **B3 (latent Laplace)**.
- **Communication:** mean-only latent = 0.61× the raw weights; any full/block covariance
  is far larger than the weights (up to 312 TB/client). Only **mean-only or low-rank**
  precision is viable to send.

## Why a clean full run was not produced

Per-model cost is **~2 h on an A40** (300-step fine-tune + encode + refinement + decode +
eval). Two SLURM jobs (1248691 @2 h, 1252264 @6 h) each timed out after the central
sweep + ~1 client, and `round_trip.py` only writes its report after *all* clients finish,
so each timeout produced nothing. The GPU-side-loss fix removed the cross-device autograd
thrash but not the dominant cost — the refinement's repeated decoder forward/backward over
2048-token windows. This is an engineering limit, not new science: the central ceiling
already settles the gate.

## Recommendation — re-specify the latent arms before any federated loop

In priority order, from the proposal's own fallbacks:

1. **Decode a delta, not absolute weights.** Encode/round-trip the *difference* from the
   current global model rather than the full state dict. The reconstruction error then
   acts on a small update, not the whole network, so it no longer caps accuracy at ~44%.
   This is the single most promising change and should be the next experiment.
2. **Test a bigger checkpoint as a ceiling check** (3B: 65.3% @10 steps). Still ~12 pts
   short of the originals, so this alone is likely insufficient, but it bounds how much of
   the gap is checkpoint capacity vs. method.
3. **Keep refinement, drop B2.** All Bayesian arms use B3 (latent Laplace); B2 is off the
   table (mean-only encoder).

If a confirmatory multi-client round-trip is still wanted, first make `round_trip.py`
**write its report incrementally** (central immediately, then append per client) and cut
`--refine-steps` to `0 10` and `--client-ft-steps`, so a partial run still yields a usable
`round_trip.md`. Budget ~2 h/model on A40 (or try l40s/rtx6000).

## Status

Phase-1 gate is **answered (no-go for the absolute-weight formulation)**. No federated
harness has been built, per the phase gate in `CLAUDE.md`. Next decision point is whether
to pursue the delta-decode reformulation (recommended) before closing out the idea.
