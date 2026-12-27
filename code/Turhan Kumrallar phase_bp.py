# Turhan Kumrallar | Phase-BP | Online Permuted MNIST
# I use seed 42 and 1,000 images for a quick check. For a full run I add --train.
# My reference for the network and training settings is Dohare (2024).
# https://github.com/shibhansh/loss-of-plasticity/tree/3138c5556859e0e2918d40f113b40699b6575cfa

import argparse
import csv
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
LR = 0.003

# I save the initial magnitude of each Fourier coefficient for every neuron.
def state(w):
    z = fft(w.detach())
    return [z, z.abs(), torch.sgn(z)]


@torch.no_grad()
def update(w, g, s, lr):
    G = fft(g)
    z, mag, unit = s
    # After the gradient step, I keep the new angle and restore the original magnitude.
    z.add_(G, alpha=-lr)
    z.copy_(torch.sgn(z) * mag)
    # I keep DC and Nyquist fixed because both coefficients are real.
    z[:, :: z.size(1) - 1] = unit[:, :: z.size(1) - 1] * mag[:, :: z.size(1) - 1]
    w.copy_(inv(z))


def fft(x):
    return torch.fft.rfft(x, norm="ortho")


def inv(x):
    return torch.fft.irfft(x, norm="ortho")


# I keep the same order of random draws for the comparison with Dohare's code.
class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        widths = [784, 100, 100, 100, 10]
        for i in range(4):
            layer = nn.Linear(widths[i], widths[i + 1])
            activation = "relu" if i < 3 else "linear"
            nn.init.kaiming_uniform_(layer.weight, nonlinearity=activation)
            nn.init.zeros_(layer.bias)
            self.layers.append(layer)

    def predict(self, x):
        hidden = []
        for i in range(3):
            x = F.relu(self.layers[i](x))
            hidden.append(x)
        return self.layers[3](x), hidden


class PhaseBP:
    def __init__(self, net, lr=0.003):
        self.net = net
        self.lr = lr
        self.spectra = [state(layer.weight) for layer in net.layers]

    def learn(self, x, target):
        self.net.zero_grad(set_to_none=True)
        scores, _ = self.net.predict(x)
        loss = F.cross_entropy(scores, target)
        loss.backward()
        with torch.no_grad():
            for layer, spectrum in zip(self.net.layers, self.spectra):
                update(layer.weight, layer.weight.grad, spectrum, self.lr)
                layer.bias.add_(layer.bias.grad, alpha=-self.lr)
        return loss.detach(), scores.detach()


def build(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    return PhaseBP(DigitNet(), LR)


# I use the local MNIST files if I already have them. Otherwise I download them.
def dataset(root, test=False):
    prefix, n = ("t10k", 10000) if test else ("train", 60000)
    raw = root / "MNIST" / "raw"
    images = raw / (prefix + "-images-idx3-ubyte")
    labels = raw / (prefix + "-labels-idx1-ubyte")
    if not (images.exists() and labels.exists()):
        from torchvision.datasets import MNIST

        MNIST(root=str(root), train=not test, download=True)
    x = np.memmap(images, dtype="uint8", mode="r", offset=16, shape=(n, 784))
    y = np.memmap(labels, dtype="uint8", mode="r", offset=8, shape=(n,))
    return x, y


def stream(seed, count):
    rng = np.random.RandomState(seed)
    order = np.random.RandomState(123).permutation(60000)
    pixels = np.arange(784)
    for task in range(1, count + 1):
        pixels = pixels[rng.permutation(784)]
        order = order[rng.permutation(60000)]
        yield task, pixels, order


# I score each prediction before I update the weights for that image.
def train(model, root, folder, seed, tasks, examples):
    x, y = dataset(root)
    start = time.monotonic()
    with (folder / "Phase-BP.csv").open("x", newline="", buffering=1) as log:
        writer = csv.writer(log)
        writer.writerow(["task", "examples", "correct", "accuracy", "seconds"])
        for task, pixels, order in stream(seed, tasks):
            correct = 0
            labels = torch.from_numpy(y[order].astype("int64"))
            for k in range(0, examples, 1000):
                block = torch.from_numpy(x[order[k : k + 1000, None], pixels]).float().div_(255)
                for i in range(len(block)):
                    j = k + i
                    loss, out = model.learn(block[i : i + 1], labels[j : j + 1])
                    if not math.isfinite(loss.item()):
                        raise ArithmeticError((task, j))
                    correct += int(out.argmax().item() == labels[j].item())
                n = k + len(block)
                accuracy = 100 * correct / n
                elapsed = time.monotonic() - start
                writer.writerow([task, n, correct, f"{accuracy:.6f}", round(elapsed, 2)])
                if n == 1000 or n % 10000 == 0:
                    print(
                        f"{task}/{tasks}  {n}/{examples}  {accuracy:.2f}%  {elapsed:.1f} s",
                        flush=True,
                    )

            snapshot = dict(
                task=task,
                examples=examples,
                seed=seed,
                net=model.net.state_dict(),
                torch=torch.get_rng_state(),
                spectra=model.spectra,
            )
            torch.save(snapshot, folder / "temporary.pt")
            (folder / "temporary.pt").replace(folder / "Phase-BP.pt")


# I check the magnitudes, the two real coefficients and the length of each row.
def check_phase():
    for width in (100, 784):
        w = torch.randn(10, width, dtype=torch.float64)
        g = torch.randn_like(w)
        before = fft(w)
        s = state(w)
        update(w, g, s, LR)
        after = fft(w)
        torch.testing.assert_close(after.abs(), before.abs())
        torch.testing.assert_close(after[:, [0, -1]], before[:, [0, -1]])
        torch.testing.assert_close(w.norm(dim=1), inv(before).norm(dim=1))
        assert not torch.allclose(after, before)


@torch.no_grad()
def recall(model, root, folder, seed, tasks):
    x, y = dataset(root, test=True)
    model.net.eval()
    with (folder / "frozen.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "method", "task", "accuracy"])
        for t, pixels, _ in stream(seed, tasks):
            inputs = torch.from_numpy(x[:, pixels]).float() / 255
            scores, _ = model.net.predict(inputs)
            acc = float(np.mean(scores.argmax(1).numpy() == y) * 100)
            writer.writerow([seed, "Phase-BP", t, round(acc, 2)])


def main():
    parser = argparse.ArgumentParser(description="Phase-BP / Permuted MNIST")
    parser.add_argument("--train", action="store_true", help="Run full training")
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "phase_bp_results")
    args = parser.parse_args()
    if args.tasks < 1 or not 0 <= args.seed < 2**32:
        parser.error("Choose a positive task count and a seed between 0 and 2^32-1.")
    check_phase()
    model = build(args.seed)
    mode = "train" if args.train else "test"
    folder = args.output / f"{mode}_{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    print(mode, folder, flush=True)
    tasks = args.tasks if args.train else 1
    train(model, args.data, folder, args.seed, tasks, 60000 if args.train else 1000)
    recall(model, args.data, folder, args.seed, tasks)
    print("Done", folder, flush=True)


if __name__ == "__main__":
    main()
