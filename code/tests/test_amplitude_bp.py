import unittest
from common import check_stream
import torch
from train import lr
import amplitude_bp as method
from spectral import fft


class TestMethod(unittest.TestCase):
    def test_stream(self):
        learner = check_stream("Amplitude-BP")
        self.assertEqual(hasattr(learner, "gnt"), False)

    def test_update(self):
        for n in (784, 100):
            w = torch.randn(10, n, dtype=torch.float64)
            g = torch.randn_like(w)
            v = w.clone()
            s = method.state(w)
            method.update(v, g, s, lr)
            self.assertLess(float((g * (v - w)).sum()), 0)

            self.assertLess(float((fft(v) * fft(w).conj()).imag.abs().max()), 1e-10)
