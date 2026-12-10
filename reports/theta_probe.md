# Theta probe

_Generated 2026-12-09 12:24 · checkpoint `weightspacelabs/theta-200M` · device `cpu` · eval model `model_00`._

## Latent structure

- Encoded model: benchmark ViT-small, **21,342,346 weights** (81.4 MB as float32).
- Latent is a **list of 50 windows**.
- Tokens per window: min 2048, max 2048, total **102400 tokens**.
- Latent dim per token: **128**.
- Total latent elements: **13,107,200** (dtype `torch.float32`).
- Per-window block dimension (tokens x dim): **262144**.

## Encoder: mean vs. variance

- Encoder exposes a variance: **NO**.
- Sampler source:

```python
class NormalGaussianSampler(nn.Module):
    """Produce the posterior mean used by VAE inference."""

    def __init__(self, z_dim: int) -> None:
        super().__init__()
        self.fc_mean = nn.Linear(z_dim, z_dim)
        # Not evaluated during inference, but required to load VAE checkpoints unchanged.
        self.fc_std = nn.Linear(z_dim, z_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc_mean(z)
```

> Consequence for the proposal: arm **B2 (encoder variance)** is **not** directly available; rely on **B3 (latent Laplace)**.

## Communication cost per client per round (float32)

| What is sent | Numbers | Bytes | vs. raw weights |
| --- | --- | --- | --- |
| Raw weights (FedAvg) | 21,342,346 | 81.4 MB | 1.00x |
| Latent mean only | 13,107,200 | 50.0 MB | 0.61x |
| Mean + diag + rank-8 | ~131,072,000 | 500.0 MB | 6.14x |
| Mean + block-diag (per window) | ~1,718,006,579,200 | 6.3 TB | 80497.55x |
| Mean + FULL covariance | ~85,899,365,580,800 | 312.5 TB | 4024832.40x |

> The latent only beats raw weights if its dimension is small. Read the 'vs. raw weights' column: mean-only and low-rank are the viable regimes.
