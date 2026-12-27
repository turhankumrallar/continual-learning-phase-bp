import csv, sys
from recall import dest, xt, yt, restore, score, tasks, np, data

if __name__ == "__main__":
    mode = sys.argv[1]
    x, y = data("train", 60000)
    with (dest / (mode + ".csv")).open("x", newline="", buffering=1) as f:
        w = csv.writer(f)
        w.writerow(["seed", "method", "task", "steps", "accuracy"])
        for seed in [42, 43, 44]:
            ps = list(tasks(seed))
            idx = np.random.RandomState(seed + 900).permutation(60000)[:3000]
            for task in [1, 101]:
                m, _ = restore(mode, seed)
                p = ps[task - 1]
                a = x[idx].index_select(1, p)
                b = y[idx]
                z = xt.index_select(1, p)
                start = 0
                for n in [0, 100, 500, 1000, 3000]:
                    m.net.train()
                    for i in range(start, n):
                        m.learn(a[i : i + 1], b[i : i + 1])
                    start = n
                    m.net.eval()
                    w.writerow([seed, mode, task, n, score(m, z, yt)])
                print(seed, task, "done", flush=True)
