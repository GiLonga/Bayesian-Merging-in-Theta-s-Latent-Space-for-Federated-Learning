"""Theta's CIFAR-10 benchmark model and data utilities.

Theta's CIFAR-10 benchmark is a ViT-small (NOT a CNN, despite the proposal's
wording): timm vit_small_patch16_224 adapted to 32x32 / patch 4 / 10 classes.
Pretrained checkpoints live in the HF dataset weightspacelabs/eval-zoo-vit-cifar10.

Shared by probe_theta.py and round_trip.py. Nothing here touches Theta; it only
builds models, loads data, evaluates accuracy, and makes Dirichlet client splits.
"""
from __future__ import annotations

import copy

import numpy as np
import timm
import torch
import torchvision
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from torch.utils.data import DataLoader, Subset

EVAL_ZOO = "weightspacelabs/eval-zoo-vit-cifar10"
NORM_MEAN = (0.4914, 0.4822, 0.4465)
NORM_STD = (0.2470, 0.2435, 0.2616)


def device(require_cuda: bool = False) -> str:
    if torch.cuda.is_available():
        return "cuda"
    if require_cuda:
        raise RuntimeError(
            "CUDA not available. On this cluster the GPU-a100/a100s nodes have a "
            "broken driver state; submit to GPU-a40/GPU-rtx6000/GPU-l40s instead."
        )
    return "cpu"


def make_vit() -> nn.Module:
    """The exact architecture Theta was benchmarked on (see refine.ipynb)."""
    return timm.create_model(
        "vit_small_patch16_224", img_size=32, patch_size=4, num_classes=10
    )


def load_eval_zoo_vit(model: str = "model_00", epoch: int = 100) -> nn.Module:
    """Load a pretrained eval-zoo checkpoint into the benchmark ViT."""
    path = hf_hub_download(
        EVAL_ZOO, f"models/{model}/epoch_{epoch}.safetensors", repo_type="dataset"
    )
    net = make_vit()
    net.load_state_dict(load_file(path))
    return net


def _transform(train: bool):
    tfms = [torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(NORM_MEAN, NORM_STD)]
    if train:
        tfms = [torchvision.transforms.RandomCrop(32, padding=4),
                torchvision.transforms.RandomHorizontalFlip()] + tfms
    return torchvision.transforms.Compose(tfms)


def cifar10(train: bool, root: str = "data"):
    return torchvision.datasets.CIFAR10(
        root, train=train, download=True, transform=_transform(train)
    )


@torch.inference_mode()
def accuracy(network: nn.Module, dataset=None, batch_size: int = 256) -> float:
    """Top-1 accuracy in percent on CIFAR-10 test (or a given dataset)."""
    if dataset is None:
        dataset = cifar10(train=False)
    network = network.to(device()).eval()
    correct = 0
    for images, labels in DataLoader(dataset, batch_size=batch_size, num_workers=2):
        preds = network(images.to(device())).argmax(1)
        correct += (preds == labels.to(device())).sum().item()
    return 100 * correct / len(dataset)


def dirichlet_split(labels: np.ndarray, n_clients: int, alpha: float, seed: int = 0):
    """Partition sample indices across clients by a Dirichlet(alpha) label split.

    Small alpha => strongly non-IID; large alpha => near-IID. Returns a list of
    index arrays, one per client.
    """
    rng = np.random.default_rng(seed)
    n_classes = int(labels.max()) + 1
    client_idx: list[list[int]] = [[] for _ in range(n_clients)]
    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(np.repeat(alpha, n_clients))
        cuts = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx_c, cuts)):
            client_idx[k].extend(part.tolist())
    return [np.array(sorted(ix)) for ix in client_idx]


def finetune(net: nn.Module, train_subset, steps: int = 300, lr: float = 1e-4,
             batch_size: int = 128, seed: int = 0) -> nn.Module:
    """Fine-tune a copy of `net` on a data subset for a fixed number of steps.

    Used to produce locally-trained client models to round-trip. Returns a new
    model; does not mutate the input.
    """
    torch.manual_seed(seed)
    net = copy.deepcopy(net).to(device()).train()
    loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                        num_workers=2, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    loss_fn = nn.CrossEntropyLoss()
    step = 0
    while step < steps:
        for images, labels in loader:
            if step >= steps:
                break
            opt.zero_grad()
            loss = loss_fn(net(images.to(device())), labels.to(device()))
            loss.backward()
            opt.step()
            step += 1
    return net.eval()
