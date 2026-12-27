"""Evaluate final checkpoints on held-out permutations and paired returns."""

from train import build, ref, here, torch, np, methods

raw = ref / "data/MNIST/raw"
dest = here / "results" / "recall"
dest.mkdir(parents=True, exist_ok=True)


def data(prefix, n):
    x = np.fromfile(raw / (prefix + "-images-idx3-ubyte"), np.uint8, offset=16).reshape(n, 784)
    y = np.fromfile(raw / (prefix + "-labels-idx1-ubyte"), np.uint8, offset=8)
    return torch.tensor(x).float() / 255, torch.tensor(y).long()


xt, yt = data("t10k", 10000)


def restore(mode, seed):
    path = here / str(seed) / (mode + ".pt")
    s = torch.load(path, map_location="cpu", weights_only=True)
    assert s["task"] == 100
    m = build(mode, seed)
    m.net.load_state_dict(s["net"])
    for k, v in s.get("gnt", {}).items():
        setattr(m.gnt, k, v)
    if "spectra" in s:
        m.spectra[:] = s["spectra"]
    if "torch" in s:
        torch.set_rng_state(s["torch"])
    return m, s.get("cols")


def tasks(seed):
    rng = np.random.RandomState(seed)
    p = np.arange(784)
    for i in range(101):
        p = p[rng.permutation(784)]
        rng.permutation(60000)
        yield torch.tensor(p)


@torch.no_grad()
def score(m, x, y):
    return int((m.net.predict(x)[0].argmax(1) == y).sum()) / 100
