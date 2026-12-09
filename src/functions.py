"""The five benchmark functions (from the SFU library) used as fitness functions.

Every function takes a list of d numbers and returns one number.
All five have a global minimum of 0, so the error of a solution is just f(x).
"""
import math


def sphere(x):
    """Sphere: the sum of squares. One minimum, f = 0 at x = (0, ..., 0)."""
    total = 0.0
    for xi in x:
        total += xi * xi
    return total


def rosenbrock(x):
    """Rosenbrock: a long narrow curved valley. f = 0 at x = (1, ..., 1)."""
    total = 0.0
    for i in range(len(x) - 1):
        total += 100 * (x[i + 1] - x[i] ** 2) ** 2 + (x[i] - 1) ** 2
    return total


def rastrigin(x):
    """Rastrigin: many regular local minima. f = 0 at x = (0, ..., 0)."""
    total = 10.0 * len(x)
    for xi in x:
        total += xi * xi - 10 * math.cos(2 * math.pi * xi)
    return total


def ackley(x):
    """Ackley: a nearly flat outer area with a deep hole in the middle. f = 0 at 0."""
    d = len(x)
    squares = 0.0
    cosines = 0.0
    for xi in x:
        squares += xi * xi
        cosines += math.cos(2 * math.pi * xi)
    return -20 * math.exp(-0.2 * math.sqrt(squares / d)) - math.exp(cosines / d) + 20 + math.e


def griewank(x):
    """Griewank: a wide bowl covered with many small local minima. f = 0 at 0."""
    total = 0.0
    product = 1.0
    for i in range(len(x)):
        total += x[i] * x[i] / 4000
        product *= math.cos(x[i] / math.sqrt(i + 1))
    return total - product + 1


# name: (function, lowest value of each variable, highest value, value of x at the minimum)
FUNCTIONS = {
    "Sphere": (sphere, -5.12, 5.12, 0.0),
    "Rosenbrock": (rosenbrock, -5.0, 10.0, 1.0),
    "Rastrigin": (rastrigin, -5.12, 5.12, 0.0),
    "Ackley": (ackley, -32.768, 32.768, 0.0),
    "Griewank": (griewank, -600.0, 600.0, 0.0),
}

DIMENSIONS = [2, 5, 10, 20]   # the four problem sizes
TARGET = 0.01                 # a run is a success if its best f is below this


def get_function(name):
    """Return (function, low, high) for a function name."""
    func, low, high, best_x = FUNCTIONS[name]
    return func, low, high


def best_point(name, d):
    """Return the known best point of a function in d dimensions."""
    return [FUNCTIONS[name][3]] * d


def default_budget(d):
    """The number of fitness evaluations every algorithm gets: 5,000 per variable."""
    return 5000 * d


class Counter:
    """Wraps a function and counts how many times it is called (fitness evaluations)."""

    def __init__(self, func):
        self.func = func
        self.count = 0

    def __call__(self, x):
        self.count += 1
        return self.func(x)


def clip(value, low, high):
    """Keep a value inside [low, high]."""
    return max(low, min(high, value))


def random_point(d, low, high, rng):
    """Return a random point with d values in [low, high]."""
    return [rng.uniform(low, high) for _ in range(d)]
