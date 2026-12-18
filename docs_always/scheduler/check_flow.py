"""Numerical examples from README.md. Only the Python 3 standard library is needed."""

import math


def grid(shift, n=29):
    base = [(n - i) / n for i in range(n + 1)]
    return [shift * u / (1 + (shift - 1) * u) for u in base]


def gaussian_velocity(x, t):
    """Independent Z ~ N(0,1), Y ~ N(2,1)."""
    variance = (1 - t) ** 2 + t**2
    return 2 + (2 * t - 1) * (x - 2 * t) / variance


def gaussian_solution(z, t):
    return 2 * t + math.sqrt((1 - t) ** 2 + t**2) * z


def integrate(field, z, n, *, heun=False):
    x, h = z, 1 / n
    for i in range(n):
        v = field(x, i / n)
        if heun:
            v = (v + field(x + h * v, (i + 1) / n)) / 2
        x += h * v
    return x


def check_regression():
    # Same observed position, equally likely labels +2 and -2.
    for prediction in (-2, 0, 1, 2):
        loss = ((prediction - 2) ** 2 + (prediction + 2) ** 2) / 2
        assert loss == prediction**2 + 4

    # Exact one-step endpoint only when we use the paired velocity here.
    z, y, t = -1, 3, 0.25
    x, u = (1 - t) * z + t * y, y - z
    assert x == 0 and u == 4
    assert x + (1 - t) * u == y
    assert x - t * u == z
    assert x + 0.1 * u == 0.4


def check_ode():
    z = 1
    true_end = gaussian_solution(z, 1)
    print("Gaussian example, z = 1, exact endpoint = 3")
    print("steps     Euler       error       Heun        error")
    for n in (1, 2, 4, 8, 16, 32, 64):
        a = integrate(gaussian_velocity, z, n)
        b = integrate(gaussian_velocity, z, n, heun=True)
        print(
            f"{n:5d}  {a:10.7f}  {abs(a-true_end):10.7f}  "
            f"{b:10.7f}  {abs(b-true_end):10.7f}"
        )
    assert integrate(gaussian_velocity, z, 2) == 2.5
    assert abs(a - true_end) < 0.02 and abs(b - true_end) < 0.0001
    for t in (0.1, 0.5, 0.8):
        h = 1e-5
        slope = (gaussian_solution(z, t + h) - gaussian_solution(z, t - h)) / (2 * h)
        expected = gaussian_velocity(gaussian_solution(z, t), t)
        assert math.isclose(slope, expected, abs_tol=1e-8)


def check_schedule():
    print("\nH3 grids in real arithmetic, rounded using Python float")
    print(" i    sigma_v    sigma_a        t_v        t_a        h_v        h_a")
    video, audio = grid(12), grid(3)
    for i in range(29):
        sv, sa = video[i], audio[i]
        hv, ha = sv - video[i + 1], sa - audio[i + 1]
        values = (sv, sa, 1 - sv, 1 - sa, hv, ha)
        print(f"{i:2d}", *(f"{a:10.7f}" for a in values))
    print("29  0.0000000  0.0000000     endpoint")
    for g in (video, audio):
        x, velocity = 0.8, 1.2
        assert g[0] == 1 and g[-1] == 0
        for s, sn in zip(g, g[1:]):
            assert s > sn
            clean = x + s * velocity
            blend = (sn / s) * x + (1 - sn / s) * clean
            euler = x + (s - sn) * velocity
            reverse = x + (sn - s) * (-velocity)
            assert abs(blend - euler) < 1e-12 and euler == reverse
            x = blend
        assert abs(x - 2) < 1e-12


def check_fast_interval():
    # Reproduce the example velocities in FAST.md using the video grid.
    g = grid(12)
    v0, v1, v6 = 1.00, 1.02, 1.08
    predicted, interpolated = 0.0, 0.0
    for k in range(2, 6):
        p = v1 + 0.35 * (g[k] - g[1]) / (g[1] - g[0]) * (v1 - v0)
        q = v1 + (g[k] - g[1]) / (g[6] - g[1]) * (v6 - v1)
        h = g[k] - g[k + 1]
        predicted += h * p
        interpolated += h * q
    h6 = g[6] - g[7]
    correction = interpolated - predicted
    update = v6 + correction / h6
    assert abs(predicted + h6 * update - interpolated - h6 * v6) < 1e-12
    print(f"\nFAST: E = {correction:.9f}, v6 = {v6:.2f}, update = {update:.6f}")


if __name__ == "__main__":
    check_regression()
    check_ode()
    check_schedule()
    check_fast_interval()
    print("All checks passed.")
