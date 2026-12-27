import csv
from recall import dest, xt, yt, restore, score, methods, tasks, np

if __name__ == "__main__":
    x, y = xt.cuda(), yt.cuda()
    with (dest / "frozen.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "method", "task", "accuracy"])
        for seed in [42, 43, 44]:
            nets = {}
            ps = list(tasks(seed))
            for mode in methods:
                m, p = restore(mode, seed)
                if p is not None:
                    assert np.array_equal(np.asarray(p), ps[99].numpy())
                m.net.cuda().eval()
                nets[mode] = m
            for t, p in enumerate(ps, 1):
                z = x.index_select(1, p.cuda())
                for k, m in nets.items():
                    w.writerow([seed, k, t, score(m, z, y)])
            print(seed, "done", flush=True)
