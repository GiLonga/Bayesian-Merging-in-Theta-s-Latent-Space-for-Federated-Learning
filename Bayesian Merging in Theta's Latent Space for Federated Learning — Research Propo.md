# Bayesian Merging in Theta's Latent Space for Federated Learning — Research Proposal

Dec 9, 2026 · @gviga

## Summary

We propose merging federated client models by Bayesian aggregation (a product of Gaussians) in the latent space of Theta, a pretrained foundation model of neural-network weights. The core claim: full-covariance Bayesian aggregation, impractical over millions of raw weights, becomes tractable in a compact latent space. That could give better global models in fewer rounds when client data is non-IID.

The first experiment is a CIFAR-10 CNN federated across 10 clients with Dirichlet splits. It compares three latent aggregators with FedAvg, FedProx and weight-space Bayesian merging. The go/no-go test comes first: how much accuracy Theta's encode–decode round trip loses on this CNN before any merging.

## Background: Theta

[Theta](https://github.com/weightspacelabs/theta) is a conditional VAE over model weights. It encodes a PyTorch model's state dict into a latent and decodes a latent back into working weights. It was trained on 50,000 open-weight models drawn from over 3.2 million on Hugging Face. The code is MIT licensed; checkpoints may carry their own terms on their model cards.

- Install: `pip install wsl-theta` (Python 3.10+). Entry points: `WeightSpacePipeline` (encode/decode) and `ThetaModel` (core model).
- Checkpoints: `weightspacelabs/theta-200M`, `theta-1B`, `theta-3B` on Hugging Face. Examples assume a CUDA GPU; the latent size is not documented.
- Notebooks: `quickstart`, `embed` (sec. 5.1), `refine` (5.2 reconstruction, 5.3 refinement), `train` (5.4 latent optimization).
- Maturity: 3 commits and 10 stars on main as of 8 Dec 2026, with no releases.

Reported results (README):

| Checkpoint | Reconstruction top-1 | After 10 refinement steps | Latent-optimization speedup over Adam |
| --- | --- | --- | --- |
| 200M | 37.9% | 44.6% | 1.33× |
| 1B | 47.7% | 55.1% | 1.23× |
| 3B | 55.0% | 65.3% | 1.46× |

The original models average 77.7%. On the CIFAR-10 CNN, Adam needs 7,934 steps to reach 66% test accuracy versus 3,534–5,037 for latent optimization (2,822 with Theta-200M plus the shell constraint, 2.81×).

**Why this matters for federated learning.** FedAvg averages raw weights. Under non-IID data, client models drift apart and averaging them loses accuracy, partly because of permutation symmetries. Bayesian aggregation weights each client by its uncertainty, but in weight space it is limited to diagonal or low-rank covariances. A good latent space might fix both problems: it could absorb the symmetries, and it is small enough for full covariances.

## Related work and the gap

Each nearby line of work has one ingredient but not both: latent-space aggregation, or Bayesian aggregation. A search on 9 Dec 2026 found no paper combining Bayesian (precision-weighted) aggregation with the latent space of a pretrained weight foundation model.

| Work | Aggregates in | Bayesian? | Federated? | What it lacks for this idea |
| --- | --- | --- | --- | --- |
| [LS-Merge](https://icml.cc/virtual/2026/68105) (2026) | Latent of a transformer VAE over LLM weights | No (interpolation) | No | Uncertainty weighting; FL setting |
| [pFedGPA](https://doi.org/10.48550/arXiv.2409.05701) (Lai 2024) | Latent code, diffusion denoising | No | Yes | Pretrained weight model; posterior aggregation |
| [FOLA](https://doi.org/10.48550/arXiv.2102.01936) (Liu 2021) | Raw weights, Gaussian product | Yes (Laplace) | Yes | Latent space; full covariance |
| [FedPA](https://doi.org/10.48550/arXiv.2010.05273) (Al-Shedivat 2020) | Raw weights, posterior averaging | Yes | Yes | Latent space |
| [Fisher merging](https://doi.org/10.48550/arXiv.2111.09832) (Matena & Raffel 2021) | Raw weights, diagonal Fisher | Yes (approx.) | No | Latent space; full covariance |

LS-Merge reports that latent interpolation is more robust than direct weight averaging. That supports using a latent for merging at all. A 2026 [survey of weight space learning](https://doi.org/10.48550/arXiv.2603.10090) lists federated learning as an application, with the server keeping a generative model of weight space.

None of these papers was read in full; descriptions come from abstracts and search snippets. Before writing the paper, read pFedGPA and LS-Merge in full, and run a fresh arXiv search for the last few weeks.

## Method

Each round, every client sends a Gaussian over Theta's latent instead of its weights. The server multiplies these Gaussians, corrects for the prior, decodes the merged mean and broadcasts it.

&#91;embedded content: one federated round · K clients, one server merge, one decode\]

Only a latent mean and precision leave each client; the Theta decoder is the only step that turns latents back into weights.

**Client k.** Train locally from the current global model, then form a latent posterior q\_k(z) = N(μ\_k, Λ\_k⁻¹). There are two ways to get it, and comparing them is part of the study:

1. **Encoder posterior (cheap).** Take μ\_k and σ\_k² from Theta's VAE encoder. This variance measures Theta's uncertainty about the *weights*, not the data's evidence about the *task*.
2. **Latent Laplace (principled).** Set μ\_k = encoder mean, then minimise the client loss L\_k(decode(z)) over z for a few steps (latent optimization). Take Λ\_k as the Hessian or empirical Fisher of L\_k(decode(z)) with respect to z, at the optimum. Use full Λ\_k if the latent is small, otherwise diagonal plus low-rank.

**Server.** Product of the client Gaussians, dividing out the prior so it is counted once rather than K times:

```latex
\Lambda^{*} = \sum_{k=1}^{K} \Lambda_k - (K-1)\,\Lambda_0, \qquad \mu^{*} = (\Lambda^{*})^{-1}\Big(\sum_{k=1}^{K} \Lambda_k \mu_k - (K-1)\,\Lambda_0 \mu_0\Big)
```

Here N(μ₀, Λ₀⁻¹) is the prior: Theta's N(0, I), or the previous round's global posterior. Λ\* must stay positive definite. Clip eigenvalues, or temper each client's precision by a factor β ∈ (0, 1\].

**Decode and broadcast.** Decode μ\* to weights, run Theta's latent refinement (10 steps in the README), and send the model to clients. Optionally keep Λ\* as the next round's prior.

**Communication.** A client sends d + d(d+1)/2 numbers for a full covariance on a d-dimensional latent, or d(r+2) for diagonal plus rank r. It sends no raw weights. This is only smaller than the weights if d is small, so the latent size must be checked first.

## Experimental design

The main test: does latent Laplace aggregation reach a target accuracy in fewer rounds than FedAvg as non-IID skew grows, at comparable bytes per round?

**Setup.** We use the small CIFAR-10 CNN from Theta's benchmarks, so a reference point exists. The data is split across 10 clients with a Dirichlet split at α ∈ {0.1, 0.5, 100}, from strongly skewed to near-IID. All clients take part every round, with E local epochs (start with E = 1 and 5). Each condition runs on 3 seeds. Theta-200M comes first; move to 1B or 3B only if the reconstruction gap is the bottleneck.

| Arm | Aggregation | Space | Covariance |
| --- | --- | --- | --- |
| A1 | FedAvg | Weights | None |
| A2 | FedProx | Weights | None |
| A3 | Diagonal Fisher merging | Weights | Diagonal |
| A4 | FOLA-style Gaussian product | Weights | Diagonal (Laplace) |
| B1 | Plain latent average (LS-Merge-style) | Theta latent | None |
| B2 | Gaussian product, encoder variance | Theta latent | Diagonal (VAE) |
| B3 | Gaussian product, latent Laplace | Theta latent | Full or low-rank |
| C | Centralised training on pooled data | Weights | Upper bound |

**Metrics.** Global test accuracy per round; rounds to reach 60% and 66% test accuracy; calibration (ECE, NLL); bytes uploaded per client per round; wall-clock time per round on client and server.

**Controls, run before any merging.**

- *Round-trip ceiling:* encode each locally trained client model and decode it, with and without refinement, then measure accuracy. This bounds every B arm.
- *K = 1 sanity check:* B2 and B3 with one client should give back that client's own model, up to the decoder error.

**Ablations.** Precision tempering β; prior choice (N(0, I) vs previous round's posterior); covariance rank r; refinement steps after decoding; Theta checkpoint size.

## Risks and open questions

The biggest risk is the decoder's reconstruction error. Averaged over Theta's benchmarks it is large (77.7% down to 37.9–55.0%), and refinement recovers only part of it.

| Risk or question | Why it matters | Check | Fallback |
| --- | --- | --- | --- |
| Round-trip accuracy loss on the CNN | Caps every latent arm; compounds over rounds | Round-trip control | Bigger checkpoint; more refinement; decode a delta added to current weights instead of absolute weights |
| Latent size and shape unknown | Sets covariance cost and bytes sent | Inspect `encode()` output | Per-token block-diagonal or low-rank Λ |
| Encoder may expose only a sample or mean | B2 needs σ² | Read `ThetaModel` source | Drop B2; rely on B3 |
| Hessian through the decoder is costly | B3's cost per client | Time one Fisher estimate | Empirical Fisher, diagonal plus low-rank, Hutchinson estimates |
| Λ\* not positive definite after prior correction | Ill-posed merge | Eigenvalue check each round | Tempering β, eigenvalue clipping |
| Encoder trained on public models | Federated fine-tunes may sit off its manifold | Compare latent norms or the KL term with the training distribution | Fine-tune the encoder on a public model zoo of the target architecture |
| CUDA assumed | Running cost | First script on Colab or a lab GPU | Theta-200M on CPU for smoke tests only |

**Privacy.** Sending latents and precisions is not a privacy guarantee: they summarise the client model and can leak training data. Any privacy claim needs differential privacy or secure aggregation on top.

## Next steps

Work proceeds in VS Code on a GPU machine, gated by the round-trip control: if decoded models lose too much accuracy, the latent arms are rethought before building the federated loop.

- [ ] **Probe Theta.** Install `wsl-theta`, check the PyPI publisher matches the GitHub org, load Theta-200M. Record latent shape and dtype, and whether the encoder returns a mean and variance.
- [ ] **Round-trip control.** Train the CIFAR-10 CNN centrally; encode, decode, refine; record accuracy. Repeat on 10 Dirichlet-split client models at α = 0.1.
- [ ] **Go/no-go.** Continue if refined round-trip accuracy is within a margin we set from the first numbers (for example, 5 points) of the original.
- [ ] **Federated harness.** Plain PyTorch loop (or Flower) with arms A1, A2, B1; the Dirichlet splitter; per-round logging of accuracy, ECE and bytes.
- [ ] **Bayesian arms.** Add B2, then B3 (latent optimization plus Fisher), then A3 and A4 as weight-space Bayesian baselines.
- [ ] **Full grid and ablations.** Three α values × 8 arms × 3 seeds, then the ablations.
- [ ] **Literature pass.** Read pFedGPA and LS-Merge in full; search arXiv for the last few weeks; draft related work.

## References

None was read in full; the arXiv DOIs resolve but their titles were not machine-checked.

- [Theta repository](https://github.com/weightspacelabs/theta), weightspacelabs (README as of 8 Dec 2026)
- [LS-Merge: Merging Language Models in Latent Space](https://icml.cc/virtual/2026/68105), 2026
- [Lai et al. 2024, pFedGPA: Diffusion-based Generative Parameter Aggregation for Personalized Federated Learning](https://doi.org/10.48550/arXiv.2409.05701)
- [Liu et al. 2021, A Bayesian Federated Learning Framework with Online Laplace Approximation (FOLA)](https://doi.org/10.48550/arXiv.2102.01936)
- [Al-Shedivat et al. 2020, Federated Learning via Posterior Averaging (FedPA)](https://doi.org/10.48550/arXiv.2010.05273)
- [Matena & Raffel 2021, Merging Models with Fisher-Weighted Averaging](https://doi.org/10.48550/arXiv.2111.09832)
- [A Survey of Weight Space Learning: Understanding, Representation, and Generation](https://doi.org/10.48550/arXiv.2603.10090), 2026
