"""Training data, and how it is divided between simulated clients."""

import functools
import pathlib

import numpy as np
import torch

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "cifar-100"
NUM_CLASSES = 100
MEAN = torch.tensor([0.5071, 0.4865, 0.4409]).view(3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762]).view(3, 1, 1)


def download():
    """Fetch CIFAR-100 (about 170 MB) if needed. torchvision checks the files."""
    from torchvision.datasets import CIFAR100
    CIFAR100(DATA_DIR, train=True, download=True)


def _synthetic(train):
    """Small random images whose class sets their colour pattern, for fast tests."""
    patterns = np.random.default_rng(0).uniform(0, 255, (NUM_CLASSES, 1, 1, 3))
    rng = np.random.default_rng(1 if train else 2)
    labels = rng.integers(0, NUM_CLASSES, 1000 if train else 200)
    images = patterns[labels] + rng.normal(0, 20, (len(labels), 32, 32, 3))
    return images.clip(0, 255).astype(np.uint8), labels


@functools.lru_cache(maxsize=2)
def load(dataset, train):
    """Return (uint8 images as N x 3 x 32 x 32, labels)."""
    if dataset == "synthetic":
        images, labels = _synthetic(train)
    else:
        from torchvision.datasets import CIFAR100
        source = CIFAR100(DATA_DIR, train=train, download=False)
        images, labels = source.data, np.array(source.targets)
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(labels).long()


def normalise(images):
    return (images.float() / 255 - MEAN) / STD


def partition(labels, num_clients, method, alpha, seed, max_samples=None, min_size=20):
    """Divide sample positions between clients. Every used sample goes to exactly one."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    used = rng.permutation(len(labels))[:max_samples]
    if method == "iid":
        return [np.sort(part) for part in np.array_split(used, num_clients)]

    for _ in range(100):
        parts = [[] for _ in range(num_clients)]
        for label in np.unique(labels[used]):
            members = used[labels[used] == label]
            shares = rng.dirichlet([alpha] * num_clients)
            cuts = (np.cumsum(shares)[:-1] * len(members)).astype(int)
            for part, chunk in zip(parts, np.split(members, cuts)):
                part.append(chunk)
        parts = [np.sort(np.concatenate(p)) for p in parts]
        if min(map(len, parts)) >= min_size:
            return parts
    raise ValueError("could not give every client enough samples; raise alpha or train_samples")
