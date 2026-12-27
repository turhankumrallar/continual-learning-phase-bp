import unittest
from common import check_stream
import torch
from train import lr
import phase_bp as method
from spectral import fft


class TestMethod(unittest.TestCase):
    def test_stream(self):
        learner = check_stream("Phase-BP")
        self.assertEqual(hasattr(learner, "gnt"), False)

    def test_update(self):
        for n in (784, 100):
            w = torch.randn(10, n, dtype=torch.float64)
            g = torch.randn_like(w)
            v = w.clone()
            s = method.state(w)
            method.update(v, g, s, lr)
            self.assertLess(float((g * (v - w)).sum()), 0)

            torch.testing.assert_close(fft(w).abs(), fft(v).abs())
            torch.testing.assert_close(fft(w)[:, [0, -1]], fft(v)[:, [0, -1]])
