import unittest
import torch
from demo import LIMIT, contract, loss, price, simulate, tail_mean, train


class HedgeTests(unittest.TestCase):
    def test_call_put_parity(self):
        k = torch.tensor([0.85, 1.0, 1.12])
        v = torch.tensor([0.09, 0.15, 0.11])
        torch.testing.assert_close(price(k, v, 1) - price(k, v, -1), 1-k)

    def test_upper_tail(self):
        self.assertAlmostEqual(tail_mean(torch.arange(100.)).item(), 97.)

    def test_zero_size(self):
        sample = simulate(1, 32, 0)
        base = loss(sample, torch.tensor([[0., 1.05, 0.95]]))
        torch.testing.assert_close(base, sample[2]-1)

    def test_budget_and_size_after_rounding(self):
        batch = simulate(40, 128, 1)
        model = train(epochs=4)
        size, call, put, premium = contract(model(batch[0]), batch[3], True)
        self.assertTrue((premium <= LIMIT+1e-6).all())
        self.assertTrue(((size >= 0) & (size <= 1)).all())
        self.assertTrue((put < call).all())
        torch.testing.assert_close(size*100, (size*100).round())
