"""Fit a 1D Flow Matching model with PyTorch on CPU. No downloads or model files."""

import math

import torch
from torch import nn

MU = 2.0
STD = 0.4
BATCH = 512
UPDATES = 4000
SEED = 42


def training_batch(n):
    """Independent noise and data endpoints, with one random time per pair."""
    z = torch.randn(n)
    sign = 2 * torch.randint(2, (n,)) - 1
    y = MU * sign + STD * torch.randn(n)
    t = torch.rand(n)
    x = (1 - t) * z + t * y
    return x, t, y - z


def analytic_velocity(x, t):
    """Posterior mean of Y - Z. Used for evaluation only."""
    d = (1 - t) ** 2 + (STD * t) ** 2
    k = (STD**2 * t - (1 - t)) / d
    mean_sign = torch.tanh(MU * t * x / d)
    return k * x + MU * (1 - k * t) * mean_sign


def train():
    net = nn.Sequential(
        nn.Linear(2, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 1),
    )

    def predict(x, t):
        return net(torch.stack((x, t), dim=-1)).squeeze(-1)

    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, UPDATES)
    for _ in range(UPDATES):
        x, t, target = training_batch(BATCH)
        loss = (predict(x, t) - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    net.eval()
    return predict


def euler(velocity, z, steps):
    x = z
    for i in range(steps):
        t = torch.full_like(x, i / steps)
        x = x + velocity(x, t) / steps
    return x


def mixture_cdf(x):
    # CDF of 0.5 N(-2, 0.4^2) + 0.5 N(2, 0.4^2)
    s = STD * math.sqrt(2)
    return 0.5 + 0.25 * (torch.erf((x - MU) / s) + torch.erf((x + MU) / s))


@torch.no_grad()
def report(predict):
    x, t, label = training_batch(32768)
    optimal = analytic_velocity(x, t)
    fitted = predict(x, t)
    for name, delta in [
        ("analytic vs label", optimal - label),
        ("MLP vs label", fitted - label),
        ("MLP vs analytic", fitted - optimal),
    ]:
        print(f"{name:20s}  MSE = {delta.square().mean().item():.6f}")

    # Fixed, equally weighted quantiles give every solver the same start points.
    n = 8192
    q = (torch.arange(n) + 0.5) / n
    z = math.sqrt(2) * torch.erfinv(2 * q - 1)
    print("field       steps      mean       std    P(x>0)    CDF_gap")
    for name, field in [("analytic", analytic_velocity), ("MLP", predict)]:
        for steps in (1, 4, 16, 64):
            out = euler(field, z, steps)
            # Compare CDFs immediately to the left and right of each sample.
            cdf = mixture_cdf(out.sort().values)
            gap = (cdf - q).abs().max() + 0.5 / n
            print(
                f"{name:10s}  {steps:5d}  {out.mean():9.5f}  "
                f"{out.std(unbiased=False):8.5f}  {(out > 0).float().mean():8.5f}  "
                f"{gap:9.5f}"
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    report(train())
