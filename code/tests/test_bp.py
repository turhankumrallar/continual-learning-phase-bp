import unittest
from common import check_stream
import torch
from train import build, lr


class TestMethod(unittest.TestCase):
    def test_stream(self):
        learner = check_stream("BP")
        self.assertEqual(hasattr(learner, "gnt"), False)

    def test_sgd(self):
        m = build("BP", 42)
        w = m.net.layers[0].weight
        original = w.detach().clone()
        m.learn(torch.ones(1, 784), torch.tensor([3]))
        torch.testing.assert_close(w, original - lr * w.grad)
