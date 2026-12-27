import torch
import cbp
from spectral import fft, inv, attach


def state(w):
    z = fft(w.detach())
    u = torch.linspace(0, 1, z.shape[-1])
    return torch.where(u < 1 / 3, 0.5, torch.where(u > 2 / 3, 1.5, 1.0))


@torch.no_grad()
def update(w, g, s, lr):
    G = fft(g)
    w.add_(inv(s * G), alpha=-lr)


def build(net, lr):
    return attach(cbp.build(net, lr), state, update, lr)
