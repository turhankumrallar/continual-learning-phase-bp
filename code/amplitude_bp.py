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
    mag.add_((unit.conj() * G).real, alpha=-lr).clamp_min_(0)
    z.copy_(mag * unit)
    w.copy_(inv(z))


def build(net, lr):
    return attach(bp.build(net, lr), state, update, lr)
