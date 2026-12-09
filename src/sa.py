"""Simulated annealing (SA): the extra algorithm (single solution, no population).

SA moves one solution to a random neighbour. A better neighbour is always
accepted; a worse one is accepted with probability exp(-delta / T). The
temperature T falls a little after every evaluation, so SA explores at the
start and behaves like hill climbing at the end.
"""
import math
import random
import time

from functions import Counter, TARGET, clip, default_budget, get_function, random_point


def start_temperature(f, d, low, high, rng, samples=20):
    """T0 = the standard deviation of f over a few random points (scales T to the function)."""
    values = [f(random_point(d, low, high, rng)) for _ in range(samples)]
    mean = sum(values) / samples
    return math.sqrt(sum((v - mean) ** 2 for v in values) / samples) + 1e-9


def run_sa(name, d, seed=1, budget=None, on_step=None, step_size=0.1, final_ratio=1e-6, report_every=50):
    """Run SA with the same evaluation budget as the GA and MA and return a result dict.

    step_size is a fraction of the range; it shrinks linearly to 1% of its start value.
    T falls geometrically from T0 to T0 * final_ratio over the budget.
    """
    rng = random.Random(seed)
    func, low, high = get_function(name)
    f = Counter(func)
    if budget is None:
        budget = default_budget(d)
    span = high - low
    start = time.perf_counter()

    t0 = start_temperature(f, d, low, high, rng)
    alpha = final_ratio ** (1.0 / budget)   # cooling factor per evaluation
    T = t0
    x = random_point(d, low, high, rng)
    fx = f(x)
    best_x, best_f = x[:], fx
    history = [(f.count, best_f)]
    evals_to_target = f.count if best_f < TARGET else None
    accepted = 0

    while f.count < budget:
        used = f.count / budget
        size = step_size * span * (1 - 0.99 * used)
        i = rng.randrange(d)
        y = x[:]
        y[i] = clip(y[i] + rng.gauss(0, size), low, high)
        fy = f(y)
        delta = fy - fx
        if delta < 0 or rng.random() < math.exp(-delta / T):
            x, fx = y, fy
            accepted += 1
            if fx < best_f:
                best_x, best_f = x[:], fx
                if evals_to_target is None and best_f < TARGET:
                    evals_to_target = f.count
        T *= alpha
        if f.count % report_every == 0:
            history.append((f.count, best_f))
            if on_step is not None:
                on_step(f.count // report_every, [x], best_x, best_f)

    return {
        "algorithm": "SA", "function": name, "d": d, "seed": seed, "budget": budget,
        "best_f": best_f, "best_x": best_x, "success": best_f < TARGET,
        "evals": f.count, "evals_to_target": evals_to_target, "generations": accepted,
        "time_s": time.perf_counter() - start, "history": history,
    }
