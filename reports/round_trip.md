# Round-trip control (go/no-go input)

_Generated 2026-12-09 13:58 · checkpoint `weightspacelabs/theta-200M` · device `cuda` · refinement ported from Theta `refine.ipynb`._

## Central reference ViT (round-trip ceiling + K=1 sanity check)

- Original accuracy (`model_00`): **85.1%** top-1.

| Refinement steps | Round-trip accuracy | Drop from original |
| --- | --- | --- |
| 0 | 38.2% | 46.9 pts |
| 2 | 43.3% | 41.8 pts |

> K=1 sanity check: encoding then decoding one model returns 38.2% (no refine) / 43.3% (max refine) vs. the model's own 85.1%.

## 1-client Dirichlet(alpha=0.1) round-trip

Client models: `model_00` fine-tuned 10 steps on each non-IID shard; round-tripped with 2 refinement steps.

| Client | #samples | Acc before | Acc round-trip | Drop |
| --- | --- | --- | --- | --- |
| 0 | 50000 | 83.5% | 45.9% | 37.6 pts |

- Accuracy drop across clients: mean **37.6** pts, median 37.6, min 37.6, max 37.6.
