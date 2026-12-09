"""Memetic algorithm (MA) = the GA plus hill climbing on the best solutions."""
from functions import clip
from ga import run_ga


def hill_climb(x, fx, f, low, high, steps, size, rng, budget):
    """First-improvement hill climbing (as in Lab 5).

    In each step one random variable is moved by a small normal step.
    The move is kept only if it lowers f. Every try costs one evaluation.
    """
    x = x[:]
    for _ in range(steps):
        if f.count >= budget:
            break
        i = rng.randrange(len(x))
        old = x[i]
        x[i] = clip(old + rng.gauss(0, size), low, high)
        new_f = f(x)
        if new_f < fx:
            fx = new_f          # keep the better neighbour
        else:
            x[i] = old          # undo the move
    return x, fx


def run_ma(name, d, seed=1, budget=None, on_step=None, **settings):
    """Run the MA: the same GA, with hill_climb applied after every generation."""
    return run_ga(name, d, seed=seed, budget=budget, on_step=on_step,
                  local_search=hill_climb, **settings)
