from lop.algos.bp import Backprop


def build(net, lr):
    return Backprop(net, step_size=lr, loss="nll")
