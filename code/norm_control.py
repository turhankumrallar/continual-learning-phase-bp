"""Row length control. Each CUDA batch contains three independent networks."""

from pathlib import Path

dest = Path(__file__).resolve().parent
dest = dest / "results" / "norm"
dest.mkdir(parents=True, exist_ok=True)

import time
from train import build, ref, torch, np, lr
import csv

torch.backends.cuda.matmul.allow_tf32 = False
seeds = [42, 43, 44]
models = [build("BP", s) for s in seeds]
layers = [list(m.net.layers)[::2] for m in models]
W = [torch.stack([l.weight.detach() for l in group]).cuda() for group in zip(*layers)]
B = [torch.stack([l.bias.detach() for l in group]).cuda() for group in zip(*layers)]
N = [w.norm(dim=2, keepdim=True) for w in W]
K = 40
sx = torch.zeros(K, 3, 784, device="cuda")
sy = torch.zeros(K, 3, 10, device="cuda")
hits = torch.empty(K, 3, device="cuda", dtype=torch.bool)


def steps():
    """Process K examples per stream, applying SGD before the next example."""
    for j in range(K):
        h = [sx[j]]
        for i in range(4):
            z = torch.baddbmm(B[i].unsqueeze(2), W[i], h[-1].unsqueeze(2)).squeeze(2)
            if i < 3:
                h.append(z.relu())
        hits[j].copy_(z.argmax(1) == sy[j].argmax(1))
        d = z.softmax(1) - sy[j]
        for i in reversed(range(4)):
            if i:
                prev = torch.bmm(d.unsqueeze(1), W[i]).squeeze(1) * (h[i] > 0)
            B[i].add_(d, alpha=-lr)
            W[i].addcmul_(d.unsqueeze(2), h[i].unsqueeze(1), value=-lr)
            W[i].mul_(N[i] / W[i].norm(dim=2, keepdim=True).clamp_min_(1e-30))
            if i:
                d = prev


raw = ref / "data/MNIST/raw"


def data(prefix, n):
    x = np.fromfile(raw / (prefix + "-images-idx3-ubyte"), np.uint8, offset=16).reshape(n, 784)
    y = np.fromfile(raw / (prefix + "-labels-idx1-ubyte"), np.uint8, offset=8)
    return torch.tensor(x).float() / 255, torch.tensor(y).long()


x, y = data("train", 60000)
rng = [np.random.RandomState(s) for s in seeds]
rows = [np.random.RandomState(123).permutation(60000) for s in seeds]
cols = [np.arange(784) for s in seeds]


def advance():
    for i, r in enumerate(rng):
        cols[i] = cols[i][r.permutation(784)]
        rows[i] = rows[i][r.permutation(60000)]


# CPU reference for validation and the two return branches.
def project(m):
    weights = [l.weight for l in list(m.net.layers)[::2]]
    norms = [w.detach().norm(dim=1, keepdim=True) for w in weights]

    @torch.no_grad()
    def hook(*args):
        for w, n in zip(weights, norms):
            w.mul_(n / w.norm(dim=1, keepdim=True).clamp_min_(1e-30))

    m.opt.register_step_post_hook(hook)
    return m


cp = dest / "state.pt"
old = torch.load(cp, weights_only=True) if cp.exists() else dict(task=0, records=[])
records = old["records"]
advance()
for i in range(3):
    sx[:, i] = x[rows[i][:K]][:, cols[i]]
    sy[:, i] = torch.nn.functional.one_hot(y[rows[i][:K]], 10).float()
# Capture the GPU updates on scratch weights, validate, then restore.
initial = [p.clone() for p in W + B]
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    steps()
stream.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=stream):
    steps()
for p, q in zip(W + B, initial):
    p.copy_(q)
g.replay()
for i, m in enumerate(models):
    project(m)
    for j in range(K):
        m.learn(sx[j, i : i + 1].cpu(), sy[j, i : i + 1].argmax(1).cpu())
    for a, l in enumerate(layers[i]):
        torch.testing.assert_close(W[a][i].cpu(), l.weight, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(B[a][i].cpu(), l.bias, atol=2e-5, rtol=1e-4)
print("40 steps validated per seed", time.ctime())
for p, q in zip(W + B, old.get("params", initial)):
    p.copy_(q)
X, Y = x.cuda(), y.cuda()
buf = torch.empty(60000, 3, device="cuda", dtype=torch.bool)
for t in range(1, 101):
    if t > 1:
        advance()
    if t <= old["task"]:
        continue
    tic = time.monotonic()
    xx = torch.stack(
        [
            X[torch.tensor(r, device="cuda")[:, None], torch.tensor(p, device="cuda")]
            for r, p in zip(rows, cols)
        ],
        1,
    )
    yy = torch.nn.functional.one_hot(
        Y[torch.tensor(np.stack(rows).T, device="cuda")], 10
    ).float()
    for j in range(0, 60000, K):
        sx.copy_(xx[j : j + K])
        sy.copy_(yy[j : j + K])
        g.replay()
        buf[j : j + K].copy_(hits)
    err = max((w.norm(dim=2, keepdim=True) - n).abs().max().item() for w, n in zip(W, N))
    assert err < 2e-6 and all(b.isfinite().all() for b in B)
    counts = buf.sum(0).tolist()
    np.save(dest / f"hits{t}.npy", buf.cpu().numpy())
    records.append([t, *counts, err, time.monotonic() - tic])
    torch.save(dict(task=t, params=W + B, records=records), dest / "temp.pt")
    (dest / "temp.pt").replace(cp)
    print(time.ctime(), records[-1])
