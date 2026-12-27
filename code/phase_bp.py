import torch
import bp
from spectral import fft, inv, attach


def state(w):
    z = fft(w.detach())
    return [z, z.abs(), torch.sgn(z)]


@torch.no_grad()
def update(w, g, s, lr):
    G = fft(g)
    z, mag, unit = s
    z.add_(G, alpha=-lr)
    z.copy_(torch.sgn(z) * mag)
    z[:, :: z.size(1) - 1] = unit[:, :: z.size(1) - 1] * mag[:, :: z.size(1) - 1]
    w.copy_(inv(z))


def build(net, lr):
    return attach(bp.build(net, lr), state, update, lr)
