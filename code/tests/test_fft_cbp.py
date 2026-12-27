import unittest
from common import check_stream
import torch
from train import lr
import fft_cbp as method
from spectral import fft, inv


class TestMethod(unittest.TestCase):
    def test_stream(self):
        learner = check_stream("FFT-CBP")
        self.assertEqual(hasattr(learner, "gnt"), True)

    def test_update(self):
        for n in (784, 100):
            w = torch.randn(10, n, dtype=torch.float64)
            g = torch.randn_like(w)
            v = w.clone()
            s = method.state(w)
            method.update(v, g, s, lr)
            self.assertLess(float((g * (v - w)).sum()), 0)

            torch.testing.assert_close(v, inv(fft(w) - lr * s * fft(g)))
            u = w.clone()
            method.update(u, g, 1.0, lr)
            torch.testing.assert_close(u, w - lr * g)
