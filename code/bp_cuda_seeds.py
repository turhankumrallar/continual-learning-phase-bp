"""CUDA Graphs version of BP used for seeds 43 and 44."""

from pathlib import Path
import sys, time

seed = int(sys.argv[2])
assert seed in (43, 44) and sys.argv[1] == "BP"
folder = Path(__file__).resolve().parent / str(seed)
folder.mkdir(exist_ok=True)
if (folder / "BP.csv").exists():
    raise FileExistsError(folder / "BP.csv")

from train import build, ref, torch, np, lr
from lop.algos.bp import Backprop

print(time.ctime(), seed, torch.__version__, torch.cuda.get_device_name(0))
torch.backends.cuda.matmul.allow_tf32 = False


def learner():
    net = build("BP", seed).net.to("cuda")
    assert sum(p.numel() for p in net.parameters()) == 99710
    return Backprop(net, step_size=lr, loss="nll", device="cuda")


model = learner()
raw = ref / "data/MNIST/raw"
images = np.memmap(
    raw / "train-images-idx3-ubyte", dtype="uint8", mode="r", offset=16, shape=(60000, 784)
)
targets = np.memmap(
    raw / "train-labels-idx1-ubyte", dtype="uint8", mode="r", offset=8, shape=(60000,)
)
rng = np.random.RandomState(seed)
rows = np.random.RandomState(123).permutation(60000)
cols = np.arange(784)


def task_data():
    global rows, cols
    cols = cols[rng.permutation(784)]
    rows = rows[rng.permutation(60000)]
    x = torch.from_numpy(images[rows[:, None], cols]).float().div_(255).cuda()
    y = torch.from_numpy(targets[rows].astype("int64")).cuda()
    return x, y


x, y = task_data()
K = 20
sx, sy = x[:K].clone(), y[:K].clone()
hits = torch.empty(K, device="cuda", dtype=torch.uint8)


def steps(m, dst):
    for i in range(K):
        loss, out = m.learn(sx[i : i + 1], sy[i : i + 1])
        dst[i : i + 1].copy_(out.argmax(1).eq(sy[i : i + 1]))
    return loss


stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
initial = [p.detach().clone() for p in model.net.parameters()]
torch.cuda.synchronize()
with torch.cuda.stream(stream):
    for i in range(3):
        steps(model, hits)
stream.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream):
    loss = steps(model, hits)


def reset():
    with torch.no_grad():
        for p, p0 in zip(model.net.parameters(), initial):
            p.copy_(p0)


reset()
check = learner()
expected = torch.empty_like(hits)
for i in range(0, 100, K):
    sx.copy_(x[i : i + K])
    sy.copy_(y[i : i + K])
    steps(check, expected)
    graph.replay()
    assert torch.equal(expected, hits)
for p, q in zip(model.net.parameters(), check.net.parameters()):
    torch.testing.assert_close(p, q, rtol=0, atol=0)
print("100 predictions and weights match eager CUDA exactly")
reset()
buffer = torch.empty(60000, device="cuda", dtype=torch.uint8)
with open(folder / "BP.csv", "x", buffering=1) as log:
    print("task,examples,correct,accuracy,seconds", file=log)
    start = time.monotonic()
    for task in range(1, 101):
        if task > 1:
            x, y = task_data()
        for i in range(0, 60000, K):
            sx.copy_(x[i : i + K])
            sy.copy_(y[i : i + K])
            graph.replay()
            buffer[i : i + K].copy_(hits)
            n = i + K
            if n % 1000 == 0:
                if not torch.isfinite(loss).item():
                    raise ArithmeticError((task, n))
                total = int(buffer[:n].sum().item())
                print(
                    f"{task},{n},{total},{total*100/n:.6f},{time.monotonic()-start:.2f}",
                    file=log,
                )
        np.save(folder / f"BP-{task}.npy", buffer.cpu().numpy())
        torch.save(
            dict(task=task, net=model.net.state_dict(), cols=torch.tensor(cols)),
            folder / "BP.partial",
        )
        (folder / "BP.partial").replace(folder / "BP.pt")
        print(task, total, time.monotonic() - start)
print("Done 100")
