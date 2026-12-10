"""Round-trip control -- the Phase-1 go/no-go (proposal checklist items 2-3).

Measures how much accuracy Theta's encode->decode loses on the benchmark ViT, with
and without latent refinement, plus:
  - K=1 sanity check: round-trip one model returns ~that model's accuracy;
  - 10-client Dirichlet(alpha=0.1) round-trip: the distribution of accuracy loss on
    locally fine-tuned client models (the non-IID regime the project targets).

Writes reports/round_trip.md. The refinement loop is ported from Theta's
notebooks/refine.ipynb (reconstruction refinement: latent optimization against the
target weight tokens).

Run via:
  sbatch slurm/gpu_job.sbatch scripts/round_trip.py --refine-steps 0 10 20 --n-clients 10
"""
from __future__ import annotations

import argparse
import copy
import datetime
import statistics
from pathlib import Path

import numpy as np
import torch

import cifar_vit

REPORT = Path(__file__).resolve().parent.parent / "reports" / "round_trip.md"


def refine_to(pipeline, encoded, steps: int, windows_per_batch: int = 8,
              lr: float = 0.05):
    """Return an EncodedModel whose latents were refined for `steps` latent-opt steps.

    Ported from refine.ipynb: optimise z per window-batch against the masked relative
    squared error to the stored target tokens. steps=0 returns the input unchanged.
    """
    from theta import EncodedModel

    if steps == 0:
        return encoded
    dev = cifar_vit.device()
    windows = pipeline.prepare_state(encoded.state_dict)
    refined = []
    for start in range(0, len(windows), windows_per_batch):
        batch = windows[start:start + windows_per_batch]
        # Keep the loss on the GPU: pipeline.model.decode (batch_decode) runs the
        # decoder on the GPU but returns CPU tensors, so we move its output and the
        # targets to `dev` and reduce there. (positions/signals are moved to the
        # device inside batch_decode, so they can stay on CPU here.) This avoids the
        # cross-device autograd that made refinement dominate the runtime.
        tokens = torch.stack([w.tokens for w in batch]).float().to(dev)
        mask = torch.stack([w.mask for w in batch]).to(dev)
        positions = torch.stack([w.pos for w in batch])
        signals = {name: torch.stack([w.signals[name] for w in batch])
                   for name in batch[0].signals}
        z = torch.stack([lat.float() for lat in
                         encoded.latents[start:start + windows_per_batch]]
                        ).to(dev).requires_grad_()
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            decoded = pipeline.model.decode(z, positions, signals=signals).to(dev)
            errors = (((decoded - tokens) ** 2 * mask).sum((1, 2))
                      / ((tokens ** 2) * mask).sum((1, 2)))
            opt.zero_grad()
            errors.sum().backward()
            opt.step()
        refined.extend(z.detach().cpu().unbind(0))
    return EncodedModel(latents=refined, state_dict=encoded.state_dict)


def round_trip_accuracy(pipeline, net, steps_list, batch_size: int = 8):
    """Encode `net`, then for each step count decode (refined) and score accuracy.

    Returns {steps: accuracy_percent}. steps=0 is the no-refinement baseline.
    """
    encoded = pipeline.encode(net, batch_size=batch_size)
    out = {}
    for steps in steps_list:
        refined = refine_to(pipeline, encoded, steps)
        decoded = pipeline.decode(refined, batch_size=batch_size)
        recon = copy.deepcopy(net)
        recon.load_state_dict(decoded.state_dict)
        out[steps] = cifar_vit.accuracy(recon)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="theta-200M")
    ap.add_argument("--eval-model", default="model_00")
    ap.add_argument("--refine-steps", type=int, nargs="+", default=[0, 10, 20])
    ap.add_argument("--n-clients", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--client-ft-steps", type=int, default=300)
    ap.add_argument("--max-refine-for-clients", type=int, default=10,
                    help="refine step count used when round-tripping client models")
    ap.add_argument("--max-clients", type=int, default=None,
                    help="process only the first N shards of the n-clients split "
                         "(keeps the same Dirichlet partition; for a tractable "
                         "confirmatory run). Default: all n-clients.")
    args = ap.parse_args()

    from theta import WeightSpacePipeline

    dev = cifar_vit.device(require_cuda=True)
    pipeline = WeightSpacePipeline.from_pretrained(
        f"weightspacelabs/{args.checkpoint}").to(dev)
    pipeline.model.requires_grad_(False)

    steps_list = sorted(set(args.refine_steps) | {0})

    # --- Central reference model: round-trip ceiling (also the K=1 sanity check). ---
    central = cifar_vit.load_eval_zoo_vit(args.eval_model)
    orig_acc = cifar_vit.accuracy(central)
    rt = round_trip_accuracy(pipeline, central, steps_list)

    # --- 10-client Dirichlet(alpha) round-trip on locally fine-tuned models. ---
    train = cifar_vit.cifar10(train=True)
    labels = np.array(train.targets)
    shards = cifar_vit.dirichlet_split(labels, args.n_clients, args.alpha, seed=0)
    base = cifar_vit.load_eval_zoo_vit(args.eval_model)
    client_loop = list(enumerate(shards))
    if args.max_clients is not None:
        client_loop = client_loop[:args.max_clients]
    client_rows = []
    rt_steps = args.max_refine_for_clients
    for k, idx in client_loop:
        from torch.utils.data import Subset
        client_model = cifar_vit.finetune(base, Subset(train, idx.tolist()),
                                           steps=args.client_ft_steps, seed=k)
        acc_before = cifar_vit.accuracy(client_model)
        acc_rt = round_trip_accuracy(pipeline, client_model, [rt_steps])[rt_steps]
        client_rows.append((k, len(idx), acc_before, acc_rt, acc_before - acc_rt))
        print(f"client {k}: n={len(idx)} before={acc_before:.1f} "
              f"rt={acc_rt:.1f} drop={acc_before - acc_rt:.1f}")

    drops = [r[4] for r in client_rows]

    # --- Report ---
    lines = [
        "# Round-trip control (go/no-go input)",
        "",
        f"_Generated {datetime.datetime.now():%Y-%m-%d %H:%M} · checkpoint "
        f"`weightspacelabs/{args.checkpoint}` · device `{dev}` · refinement ported "
        "from Theta `refine.ipynb`._",
        "",
        "## Central reference ViT (round-trip ceiling + K=1 sanity check)",
        "",
        f"- Original accuracy (`{args.eval_model}`): **{orig_acc:.1f}%** top-1.",
        "",
        "| Refinement steps | Round-trip accuracy | Drop from original |",
        "| --- | --- | --- |",
    ]
    for steps in steps_list:
        lines.append(f"| {steps} | {rt[steps]:.1f}% | {orig_acc - rt[steps]:.1f} pts |")
    lines += [
        "",
        f"> K=1 sanity check: encoding then decoding one model returns "
        f"{rt[0]:.1f}% (no refine) / {rt[max(steps_list)]:.1f}% (max refine) "
        f"vs. the model's own {orig_acc:.1f}%.",
        "",
        f"## Dirichlet(alpha={args.alpha}) round-trip "
        f"({len(client_rows)} of {args.n_clients} shards)",
        "",
        f"Client models: `{args.eval_model}` fine-tuned {args.client_ft_steps} steps on "
        f"each non-IID shard of a {args.n_clients}-way Dirichlet(alpha={args.alpha}) "
        f"split; round-tripped with {rt_steps} refinement steps.",
        "",
        "| Client | #samples | Acc before | Acc round-trip | Drop |",
        "| --- | --- | --- | --- | --- |",
    ]
    for k, n, b, a, d in client_rows:
        lines.append(f"| {k} | {n} | {b:.1f}% | {a:.1f}% | {d:.1f} pts |")
    lines += [
        "",
        f"- Accuracy drop across clients: mean **{statistics.mean(drops):.1f}** pts, "
        f"median {statistics.median(drops):.1f}, min {min(drops):.1f}, "
        f"max {max(drops):.1f}.",
    ]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
