# Turhan Kumrallar | FFT-CBP | Online Permuted MNIST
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

# I filter each neuron's gradient separately. I halve the low frequencies,
# leave the middle band alone and multiply the high frequencies by 1.5.


def state(w):
    z = fft(w.detach())
    u = torch.linspace(0, 1, z.shape[-1])
    return torch.where(u < 1 / 3, 0.5, torch.where(u > 2 / 3, 1.5, 1.0))


@torch.no_grad()
def update(w, g, s, lr):
    G = fft(g)
    w.add_(inv(s * G), alpha=-lr)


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


class MyCBP:
    def __init__(self, net, lr=0.003):
        self.net = net
        self.lr = lr
        self.replacement_rate = 0.0001
        self.decay_rate = 0.99
        self.maturity_threshold = 100
        self.ages = []
        self.utility = []
        self.mean_activation = []
        self.replacement_counter = []
        self.spectra = []

        # I count the three hidden layers. The last layer gives the ten digit scores.
        for layer in net.layers[:-1]:
            self.ages.append(torch.zeros_like(layer.bias))
            self.utility.append(torch.zeros_like(layer.bias))
            self.mean_activation.append(torch.zeros_like(layer.bias))
            self.replacement_counter.append(0.0)

    def select_neurons(self, i, activity):
        age = self.ages[i]
        age += 1
        decay = self.decay_rate
        correction = 1 - decay ** age

        average = self.mean_activation[i]
        average *= decay
        average += (1 - decay) * activity.mean(0)
        deviation = (activity - average / correction).abs().mean(0)

        # A row feeds one neuron. The same neuron feeds a column in the next layer.
        incoming = self.net.layers[i].weight.abs().mean(1)
        outgoing = self.net.layers[i + 1].weight.abs().mean(0)
        score = outgoing * deviation / incoming.clamp_min(torch.finfo(incoming.dtype).tiny)
        self.utility[i] *= decay
        self.utility[i] += (1 - decay) * score

        # At age 100 the neuron is still learning. I start counting at 101.
        ready = torch.where(age > self.maturity_threshold)[0]
        self.replacement_counter[i] += len(ready) * self.replacement_rate
        count = int(self.replacement_counter[i])
        if count == 0:
            return ready[:0]

        # At width 100 I usually add 0.01 per image. I keep the fraction for the next image.
        self.replacement_counter[i] -= count
        ranking = self.utility[i][ready] / correction[ready]
        lowest = ranking.topk(count, largest=False).indices
        return ready[lowest]

    def replace_neurons(self, i, ids):
        layer = self.net.layers[i]
        limit = math.sqrt(2) * math.sqrt(3 / layer.in_features)
        rows = layer.weight.new_empty(len(ids), layer.in_features)
        rows.uniform_(-limit, limit)
        layer.weight[ids] = rows
        layer.bias[ids] = 0
        self.net.layers[i + 1].weight[:, ids] = 0

        self.ages[i][ids] = 0
        self.utility[i][ids] = 0
        self.mean_activation[i][ids] = 0

    def change_weights(self):
        # I use ordinary SGD here to check CBP on its own.
        for layer in self.net.layers:
            layer.weight.add_(layer.weight.grad, alpha=-self.lr)
            layer.bias.add_(layer.bias.grad, alpha=-self.lr)

    @torch.no_grad()
    def step(self, hidden):
        self.change_weights()
        # I rank all layers first. Replacing one neuron also changes the next layer.
        selected = []
        for i, activity in enumerate(hidden):
            selected.append(self.select_neurons(i, activity))
        for i, ids in enumerate(selected):
            if len(ids):
                self.replace_neurons(i, ids)

    def learn(self, x, target):
        self.net.zero_grad(set_to_none=True)
        scores, hidden = self.net.predict(x)
        loss = F.cross_entropy(scores, target)
        loss.backward()
        self.step(hidden)
        return loss.detach(), scores.detach()


class FFTCBP(MyCBP):
    def __init__(self, net, lr=0.003):
        super().__init__(net, lr)
        self.spectra = [state(layer.weight) for layer in net.layers]

    def change_weights(self):
        for layer, gain in zip(self.net.layers, self.spectra):
            update(layer.weight, layer.weight.grad, gain, self.lr)
            layer.bias.add_(layer.bias.grad, alpha=-self.lr)


def build(seed, plain=False):
    random.seed(seed)
    torch.manual_seed(seed)
    if plain:
        return MyCBP(DigitNet(), LR)
    return FFTCBP(DigitNet(), LR)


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
    with (folder / (model.name + ".csv")).open("x", newline="", buffering=1) as log:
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
            if hasattr(model, "ages"):
                snapshot["cbp"] = dict(
                    ages=model.ages,
                    utility=model.utility,
                    mean_activation=model.mean_activation,
                    replacement_counter=model.replacement_counter,
                )
            torch.save(snapshot, folder / "temporary.pt")
            (folder / "temporary.pt").replace(folder / (model.name + ".pt"))


# I check the filtered update first. With all gains set to 1, I should get the same step as SGD.
def check_filter():
    for width in (100, 784):
        w = torch.randn(10, width, dtype=torch.float64)
        g = torch.randn_like(w)
        gain = state(w)
        v = w.clone()
        update(v, g, gain, LR)
        torch.testing.assert_close(v, inv(fft(w) - LR * gain * fft(g)))
        v = w.clone()
        update(v, g, 1.0, LR)
        torch.testing.assert_close(v, w - LR * g)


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
            writer.writerow([seed, model.name, t, round(acc, 2)])


def main(builder=build, name="FFT-CBP", check=check_filter):
    parser = argparse.ArgumentParser(description=name + " / Permuted MNIST")
    parser.add_argument("--train", action="store_true", help="Run full training")
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=None)
    if name == "FFT-CBP":
        parser.add_argument("--plain-cbp", action="store_true", help="Use SGD for the CBP comparison")
    args = parser.parse_args()
    if args.tasks < 1 or not 0 <= args.seed < 2**32:
        parser.error("Choose a positive task count and a seed between 0 and 2^32-1.")
    if getattr(args, "plain_cbp", False):
        model = build(args.seed, plain=True)
        name = "CBP"
    else:
        check()
        model = builder(args.seed)
    model.name = name
    if args.output is None:
        args.output = HERE / (name.lower().replace("-", "_") + "_results")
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
