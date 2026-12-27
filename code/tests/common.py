import torch
from train import build


def check_stream(mode):
    x = torch.Generator().manual_seed(57)
    images = torch.rand(250, 784, generator=x)
    initial = build("BP", 42).net.predict(images[:1])[0].detach()
    learner = build(mode, 42)
    for i in range(250):
        loss, out = learner.learn(images[i : i + 1], torch.tensor([i % 10]))
        if i == 0:
            torch.testing.assert_close(out, initial)
        assert torch.isfinite(loss)
    return learner
