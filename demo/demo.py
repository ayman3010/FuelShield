"""Cross-hedging with an imperfect oil proxy. The entire experiment uses synthetic data."""
import torch
from torch import nn

LIMIT = 0.01
TAIL = 0.05


def simulate(months, paths, seed):
    """Generate independent one-month scenarios, with prices normalized to one."""
    g = torch.Generator().manual_seed(seed)
    state = torch.rand(months, 3, generator=g)
    oil_vol = 0.055 + 0.095 * state[:, :1]
    basis_vol = 0.03 + 0.10 * state[:, 1:2]
    implied = oil_vol * (0.85 + 0.45 * state[:, 2:3])
    oil, basis = torch.randn(2, months, paths, generator=g)
    terminal = (oil_vol * oil - 0.5 * oil_vol.square()).exp()
    fuel = terminal * (basis_vol * basis - 0.5 * basis_vol.square()).exp()
    return state, terminal, fuel, implied


def price(strike, vol, sign):
    """Zero-rate Black-Scholes value for unit spot and total monthly volatility."""
    d = -strike.log() / vol + vol / 2
    return sign * (torch.special.ndtr(sign*d) - strike*torch.special.ndtr(sign*(d-vol)))


def contract(actions, implied, listed):
    ratio, call, put = actions.split(1, dim=1)
    if listed:
        call = (call * 40).round() / 40
        put = (put * 40).round() / 40
    # Half-spread on each leg, expressed as fractions of spot.
    debit = price(call, implied, 1) - price(put, implied, -1) + 0.002
    size = torch.minimum(ratio, LIMIT / debit.clamp_min(1e-8))
    if listed:
        size = (size * 100).floor() / 100
    return size, call, put, size * debit


def loss(batch, actions, listed=False):
    _, oil, fuel, implied = batch
    size, call, put, premium = contract(actions, implied, listed)
    payoff = size * ((oil - call).relu() - (put - oil).relu())
    return fuel - 1 - payoff + premium


def tail_mean(values):
    k = max(1, round(values.shape[-1] * TAIL))
    return values.topk(k, dim=-1).values.mean(dim=-1)


class Collar(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(3, 12), nn.Tanh(), nn.Linear(12, 3), nn.Sigmoid())

    def forward(self, state):
        size, upside, downside = self.layers(2*state-1).unbind(dim=1)
        return torch.stack([size, 1 + 0.20*upside, 0.75 + 0.20*downside], dim=1)


def train(epochs=120):
    torch.manual_seed(9)
    rule = Collar()
    adam = torch.optim.Adam(rule.parameters(), lr=0.025)
    for step in range(epochs):
        sample = simulate(32, 512, seed=2000+step)
        objective = tail_mean(loss(sample, rule(sample[0]))).mean()
        adam.zero_grad()
        objective.backward()
        adam.step()
    return rule.eval()


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = train()
    test = simulate(96, 2048, seed=865)
    fixed = torch.tensor([[1.0, 1.05, 0.95]]).expand(96, 3)
    with torch.no_grad():
        rows = {"Unhedged": test[2]-1, "Fixed collar": loss(test, fixed, True),
                "Learned collar": loss(test, model(test[0]), True)}
        print("Synthetic scenario test — mean conditional 95% expected shortfall")
        for name, x in rows.items():
            print(f"{name:16} {tail_mean(x).mean().item():.2%}")
