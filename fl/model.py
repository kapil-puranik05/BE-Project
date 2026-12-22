"""The model being trained, and how a set of weights is identified."""

import hashlib

import torch
from torch import nn

from fl.data import NUM_CLASSES, normalise


class SmallCNN(nn.Module):
    """About 0.3 million weights.

    GroupNorm is used because BatchNorm keeps running averages of each client's
    data, which FedAvg would mix between clients.
    """

    def __init__(self):
        super().__init__()

        def block(inputs, outputs):
            return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                                 nn.GroupNorm(8, outputs), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, NUM_CLASSES))

    def forward(self, x):
        return self.classifier(self.features(x))


def initial_model(seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return SmallCNN()


def train(model, images, labels, epochs, batch_size, learning_rate, seed):
    """Train in place and return the average loss."""
    generator = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    model.train()
    total = 0.0
    for _ in range(epochs):
        for batch in torch.randperm(len(labels), generator=generator).split(batch_size):
            optimiser.zero_grad()
            loss = nn.functional.cross_entropy(model(normalise(images[batch])), labels[batch])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
    return total / (len(labels) * epochs)


@torch.no_grad()
def evaluate(model, images, labels, batch_size=500):
    """Return (loss, accuracy in percent)."""
    model.eval()
    loss = correct = 0.0
    for x, y in zip(images.split(batch_size), labels.split(batch_size)):
        output = model(normalise(x))
        loss += nn.functional.cross_entropy(output, y, reduction="sum").item()
        correct += (output.argmax(1) == y).sum().item()
    return loss / len(labels), 100 * correct / len(labels)


def weights_sha256(arrays):
    """Hash of {name: numpy array}: names, types, shapes and values."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = arrays[name]
        digest.update(f"{name}|{array.dtype.str}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()
