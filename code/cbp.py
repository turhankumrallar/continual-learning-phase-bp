from lop.algos.cbp import ContinualBackprop


def build(net, lr):
    return ContinualBackprop(
        net,
        step_size=lr,
        loss="nll",
        replacement_rate=0.0001,
        decay_rate=0.99,
        maturity_threshold=100,
        util_type="adaptable_contribution",
        accumulate=True,
    )
