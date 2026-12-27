from train import build, here, torch, np, lr
from recall import data, score, xt, yt, tasks
import csv

dest = here / "results" / "norm"
seeds = [42, 43, 44]
snapshot = torch.load(dest / "state.pt", map_location="cpu", weights_only=True)
assert snapshot["task"] == 100
W, B = snapshot["params"][:4], snapshot["params"][4:]
models = [build("BP", s) for s in seeds]
layers = [list(m.net.layers)[::2] for m in models]
x, y = data("train", 60000)


def project(m):
    weights = [l.weight for l in list(m.net.layers)[::2]]
    norms = [w.detach().norm(dim=1, keepdim=True) for w in weights]

    @torch.no_grad()
    def hook(*args):
        for w, n in zip(weights, norms):
            w.mul_(n / w.norm(dim=1, keepdim=True).clamp_min_(1e-30))

    m.opt.register_step_post_hook(hook)
    return m


with open(dest / "frozen.csv", "w", newline="") as f, open(
    dest / "Norm-BP.csv", "w", newline=""
) as a:
    fw = csv.writer(f)
    aw = csv.writer(a)
    fw.writerow(["seed", "method", "task", "accuracy"])
    aw.writerow(["seed", "method", "task", "steps", "accuracy"])
    for i, s in enumerate(seeds):
        for j, l in enumerate(layers[i]):
            l.weight.data.copy_(W[j][i])
            l.bias.data.copy_(B[j][i])
        state = models[i].net.state_dict()
        torch.save(dict(task=100, net=state), dest / f"norm{s}.pt")
        r = np.random.RandomState(s)
        p = np.arange(784)
        idx = np.random.RandomState(s + 900).permutation(60000)[:3000]
        for task in range(1, 102):
            p = p[r.permutation(784)]
            r.permutation(60000)

            z = xt.index_select(1, torch.tensor(p))
            fw.writerow([s, "Norm-BP", task, score(models[i], z, yt)])
            if task in [1, 101]:
                m = project(build("BP", s))
                m.net.load_state_dict(state)
                u = x[idx][:, p]
                v = y[idx]
                start = 0
                for n in [0, 100, 500, 1000, 3000]:
                    for j in range(start, n):
                        m.learn(u[j : j + 1], v[j : j + 1])
                    start = n
                    aw.writerow([s, "Norm-BP", task, n, score(m, z, yt)])
print("Done")
