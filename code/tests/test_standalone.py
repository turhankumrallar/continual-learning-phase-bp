from pathlib import Path
from runpy import run_path
import unittest
import torch
from train import build

folder = Path(__file__).resolve().parents[1]
fft = run_path(str(folder / "Turhan Kumrallar fft_cbp.py"))
phase = run_path(str(folder / "Turhan Kumrallar phase_bp.py"))


def compare(method, images, labels, seed=42):
    reference = build(method, seed)
    if method == "Phase-BP":
        model = phase["build"](seed)
    else:
        model = fft["build"](seed, plain=method == "CBP")

    # I give both runs the same random draws when CBP replaces a neuron.
    for step in range(len(images)):
        x = images[step:step + 1]
        y = labels[step:step + 1]
        rng = torch.get_rng_state()
        expected = reference.learn(x, y)
        after = torch.get_rng_state()
        torch.set_rng_state(rng)
        actual = model.learn(x, y)
        assert torch.equal(after, torch.get_rng_state())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for a, b in zip(model.net.layers, reference.net.layers[::2]):
            assert torch.equal(a.weight, b.weight) and torch.equal(a.bias, b.bias), step
        if method != "Phase-BP":
            old = reference.gnt
            for i in range(3):
                assert torch.equal(model.ages[i], old.ages[i]), step
                assert torch.equal(model.mean_activation[i], old.mean_feature_act[i]), step
                assert torch.equal(model.utility[i], old.util[i]), step
                assert model.replacement_counter[i] == old.accumulated_num_features_to_replace[i]
    return model


class StandaloneTests(unittest.TestCase):
    def test_reference(self):
        images = torch.rand(305, 784, generator=torch.Generator().manual_seed(17))
        labels = torch.arange(305) % 10
        for name in ("CBP", "FFT-CBP", "Phase-BP"):
            with self.subTest(method=name):
                compare(name, images, labels)
