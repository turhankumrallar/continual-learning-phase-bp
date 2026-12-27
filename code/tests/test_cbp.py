import unittest
from common import check_stream


class TestMethod(unittest.TestCase):
    def test_stream(self):
        learner = check_stream("CBP")
        self.assertEqual(hasattr(learner, "gnt"), True)

    def test_maturity(self):
        m = check_stream("CBP")
        for ages in m.gnt.ages:
            self.assertTrue((ages < 250).any())
            self.assertTrue((ages == 250).any())
