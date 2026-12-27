"""Random orthogonal pairs control. Each CUDA batch contains three independent networks."""

from pathlib import Path

dest = Path(__file__).resolve().parent
dest = dest / "results" / "ro"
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


# Orthogonal bases shared across rows, independent per seed and layer.
def bases(seed):
    gen = torch.Generator().manual_seed(810000 + seed)
    out = []
    for n in (784, 100, 100, 100):
        q, r = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64, generator=gen))
        q = (q * r.diagonal().sign()).float()
        assert (q.T @ q - torch.eye(n)).abs().max() < 2e-6
        out.append(q)
    return out


Q = [torch.stack(v).cuda() for v in zip(*(bases(s) for s in seeds))]
torch.save([q.cpu() for q in Q], dest / "bases.pt")
# Z=WQ. Forward uses Z(Q^T x), backward uses Q(Z^T delta).
W = [torch.bmm(w, q) for w, q in zip(W, Q)]


def radii(w):
    a, b = w.chunk(2, -1)
    return (a * a + b * b).sqrt()


N = [radii(w) for w in W]
fixed = [w[..., :: w.size(-1) // 2].clone() for w in W]
K = 40
sx = torch.zeros(K, 3, 784, device="cuda")
sy = torch.zeros(K, 3, 10, device="cuda")
hits = torch.empty(K, 3, device="cuda", dtype=torch.bool)


def steps():
    """Process K examples per stream, applying SGD before the next example."""
    for j in range(K):
        h = [sx[j]]
        masks = []
        for i in range(4):
            h[i] = torch.bmm(h[i].unsqueeze(1), Q[i]).squeeze(1)
            z = torch.baddbmm(B[i].unsqueeze(2), W[i], h[-1].unsqueeze(2)).squeeze(2)
            if i < 3:
                masks.append(z > 0)
                h.append(z.relu())
        hits[j].copy_(z.argmax(1) == sy[j].argmax(1))
        d = z.softmax(1) - sy[j]
        for i in reversed(range(4)):
            if i:
                prev = (
                    torch.bmm(Q[i], torch.bmm(d.unsqueeze(1), W[i]).transpose(1, 2)).squeeze(2)
                    * masks[i - 1]
                )
            B[i].add_(d, alpha=-lr)
            W[i].addcmul_(d.unsqueeze(2), h[i].unsqueeze(1), value=-lr)
            a, b = W[i].chunk(2, -1)
            scale = N[i] * torch.rsqrt((a * a + b * b).clamp_min_(1e-35))
            a.mul_(scale)
            b.mul_(scale)
            # Hold two coordinates fixed like DC and Nyquist in real FFT.
            W[i][..., :: W[i].size(-1) // 2].copy_(fixed[i])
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
def project(m, i, resume=False):
    weights = [l.weight for l in list(m.net.layers)[::2]]
    qs = [q[i].cpu() for q in Q]
    zs = (
        [w[i].cpu().clone() for w in W]
        if resume
        else [w.detach() @ q for w, q in zip(weights, qs)]
    )
    ns = [n[i].cpu() for n in N]

    @torch.no_grad()
    def hook(*args):
        for w, q, z, n in zip(weights, qs, zs, ns):
            pairs = z.reshape(len(z), 2, -1)[:, :, 1:]
            pairs.add_((w.grad @ q).reshape(len(z), 2, -1)[:, :, 1:], alpha=-lr)
            pairs.mul_(n[:, None, 1:] / pairs.norm(dim=1, keepdim=True).clamp_min(1e-30))
            w.copy_(z @ q.T)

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
    project(m, i)
    for j in range(K):
        m.learn(sx[j, i : i + 1].cpu(), sy[j, i : i + 1].argmax(1).cpu())
    for a, l in enumerate(layers[i]):
        torch.testing.assert_close(
            W[a][i].cpu() @ Q[a][i].cpu().T, l.weight, atol=2e-5, rtol=1e-4
        )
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
    err = max((radii(w) - n).abs().max().item() for w, n in zip(W, N))
    assert all(torch.equal(w[..., :: w.size(-1) // 2], v) for w, v in zip(W, fixed))
    assert err < 2e-6 and all(b.isfinite().all() for b in B)
    counts = buf.sum(0).tolist()
    np.save(dest / f"hits{t}.npy", buf.cpu().numpy())
    records.append([t, *counts, err, time.monotonic() - tic])
    torch.save(dict(task=t, params=W + B, records=records), dest / "temp.pt")
    (dest / "temp.pt").replace(cp)
    print(time.ctime(), records[-1])
