import torch


def fft(x):
    return torch.fft.rfft(x, norm="ortho")


def inv(x):
    return torch.fft.irfft(x, norm="ortho")


def attach(model, init, update, lr):
    layers = list(model.net.layers)[::2]
    assert len(layers) == 4
    model.spectra = [init(layer.weight) for layer in layers]

    @torch.no_grad()
    def step():
        for layer, s in zip(layers, model.spectra):
            update(layer.weight, layer.weight.grad, s, lr)
            layer.bias.add_(layer.bias.grad, alpha=-lr)

    model.opt.step = step
    return model
