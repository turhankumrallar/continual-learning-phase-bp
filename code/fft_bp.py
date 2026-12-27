import bp
from fft_cbp import state, update
from spectral import attach


def build(net, lr):
    return attach(bp.build(net, lr), state, update, lr)
