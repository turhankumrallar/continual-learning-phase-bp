from train import build, here, torch, np, lr
from recall import data, score, xt, yt, tasks
import csv

dest = here / "results" / "ro"
seeds = [42, 43, 44]
snapshot = torch.load(dest / "state.pt", map_location="cuda", weights_only=True)
assert snapshot["task"] == 100
W, B = snapshot["params"][:4], snapshot["params"][4:]
models = [build("BP", s) for s in seeds]
layers = [list(m.net.layers)[::2] for m in models]
x, y = data("train", 60000)
torch.backends.cuda.matmul.allow_tf32 = False
Q = torch.load(dest / "bases.pt", weights_only=True, map_location="cuda")


def radii(w):
    a, b = w.chunk(2, -1)
    return (a * a + b * b).sqrt()


N = [
    radii(torch.bmm(torch.stack([l.weight.detach() for l in group]).cuda(), q))
    for group, q in zip(zip(*layers), Q)
]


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


with open(dest / "frozen.csv", "w", newline="") as f, open(
    dest / "RO-Phase-BP.csv", "w", newline=""
) as a:
    fw = csv.writer(f)
    aw = csv.writer(a)
    fw.writerow(["seed", "method", "task", "accuracy"])
    aw.writerow(["seed", "method", "task", "steps", "accuracy"])
    for i, s in enumerate(seeds):
        for j, l in enumerate(layers[i]):
            l.weight.data.copy_(W[j][i] @ Q[j][i].T)
            l.bias.data.copy_(B[j][i])
        state = models[i].net.state_dict()
        torch.save(dict(task=100, net=state), dest / f"ro{s}.pt")
        r = np.random.RandomState(s)
        p = np.arange(784)
        idx = np.random.RandomState(s + 900).permutation(60000)[:3000]
        for task in range(1, 102):
            p = p[r.permutation(784)]
            r.permutation(60000)

            z = xt.index_select(1, torch.tensor(p))
            fw.writerow([s, "RO-Phase-BP", task, score(models[i], z, yt)])
            if task in [1, 101]:
                m = project(build("BP", s), i, True)
                m.net.load_state_dict(state)
                u = x[idx][:, p]
                v = y[idx]
                start = 0
                for n in [0, 100, 500, 1000, 3000]:
                    for j in range(start, n):
                        m.learn(u[j : j + 1], v[j : j + 1])
                    start = n
                    aw.writerow([s, "RO-Phase-BP", task, n, score(m, z, yt)])
print("Done")
