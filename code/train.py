import sys, os, time, math, random
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch

torch.set_num_threads(1)
here = Path(__file__).resolve().parent
ref = here
sys.path.insert(0, str(ref))
from lop.nets.deep_ffnn import DeepFFNN
import bp, cbp, fft_bp, fft_cbp, phase_bp, amplitude_bp

registry = {
    "BP": bp,
    "CBP": cbp,
    "FFT-BP": fft_bp,
    "FFT-CBP": fft_cbp,
    "Phase-BP": phase_bp,
    "Amplitude-BP": amplitude_bp,
}
methods = list(registry)
lr = 0.003


def build(mode, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    net = DeepFFNN(input_size=784, num_features=100, num_outputs=10, num_hidden_layers=3)
    return registry[mode].build(net, lr)


def train(mode, seed):
    folder = here / str(seed)
    folder.mkdir(exist_ok=True)
    log = (folder / (mode + ".csv")).open("x", buffering=1)
    print("task,examples,correct,accuracy,seconds", file=log)
    raw = ref / "data/MNIST/raw"
    x = np.memmap(
        raw / "train-images-idx3-ubyte", dtype="uint8", mode="r", offset=16, shape=(60000, 784)
    )
    y = np.memmap(
        raw / "train-labels-idx1-ubyte", dtype="uint8", mode="r", offset=8, shape=(60000,)
    )
    rng = np.random.RandomState(seed)
    data_order = np.random.RandomState(123).permutation(60000)
    pixels = np.arange(784)
    model = build(mode, seed)
    start = time.monotonic()
    for task in range(1, 101):
        pixels = pixels[rng.permutation(784)]
        data_order = data_order[rng.permutation(60000)]
        hits = np.empty(60000, dtype=np.uint8)
        labels = torch.from_numpy(y[data_order].astype("int64"))
        for k in range(0, 60000, 1000):
            block = (
                torch.from_numpy(x[data_order[k : k + 1000, None], pixels]).float().div_(255)
            )
            for i in range(1000):
                j = k + i
                loss, out = model.learn(block[i : i + 1], labels[j : j + 1])
                if not math.isfinite(loss.item()):
                    raise ValueError((mode, task, j))
                hits[j] = out.argmax().item() == labels[j].item()
            total = int(hits[: k + 1000].sum())
            acc = total * 100 / (k + 1000)
            elapsed = time.monotonic() - start
            print(f"{task},{k+1000},{total},{acc:.6f},{elapsed:.1f}", file=log)
            if k == 0 or (k + 1000) % 10000 == 0:
                print(task, k + 1000, acc, elapsed, flush=True)
    save_for_recall(folder, mode, model)
    print("Done", flush=True)


def save_for_recall(folder, mode, model):

    snapshot = dict(task=100, net=model.net.state_dict(), torch=torch.get_rng_state())
    if hasattr(model, "gnt"):
        fields = (
            "ages",
            "util",
            "bias_corrected_util",
            "mean_feature_act",
            "accumulated_num_features_to_replace",
        )
        snapshot["gnt"] = {k: getattr(model.gnt, k) for k in fields}
    if mode not in ("BP", "CBP"):
        snapshot["spectra"] = model.spectra
    torch.save(snapshot, folder / (mode + ".pt"))


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=methods)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    train(args.method, args.seed)


if __name__ == "__main__":
    main()
