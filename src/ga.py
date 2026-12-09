"""Genetic algorithm (GA) for minimising a benchmark function.

A solution is a list of d real numbers. Its fitness is f(x); smaller is better.
The run stops when the fitness-evaluation budget is used up, so the GA, the MA
and SA can be compared fairly.
"""
import random
import time

from functions import Counter, TARGET, clip, default_budget, get_function, random_point


def tournament(population, scores, k, rng):
    """Pick k random solutions and return the best one (lowest f)."""
    best = rng.randrange(len(population))
    for _ in range(k - 1):
        other = rng.randrange(len(population))
        if scores[other] < scores[best]:
            best = other
    return population[best]


def crossover(p1, p2, low, high, rng):
    """Blend crossover: each child value lies on the line through the parents' values.

    For every variable a new a is drawn from [-0.25, 1.25], so the child can also
    land a little outside the two parents (this keeps the population spread out).
    """
    child = []
    for i in range(len(p1)):
        a = rng.uniform(-0.25, 1.25)
        child.append(clip(a * p1[i] + (1 - a) * p2[i], low, high))
    return child


def mutate(x, pm, size, low, high, rng):
    """Gaussian mutation: each value changes with probability pm by a normal step."""
    for i in range(len(x)):
        if rng.random() < pm:
            x[i] = clip(x[i] + rng.gauss(0, size), low, high)


def run_ga(name, d, seed=1, budget=None, pop_size=50, k=3, pc=0.9, pm=0.1, mutation_size=0.1,
           elitism=1, on_step=None, local_search=None, ls_count=5, ls_steps=20, ls_size=0.01):
    """Run the GA (or the MA, if local_search is given) and return a result dict.

    mutation_size and ls_size are fractions of the variable range (high - low).
    on_step(generation, population, best_x, best_f) is called after every generation.
    """
    rng = random.Random(seed)
    func, low, high = get_function(name)
    f = Counter(func)
    if budget is None:
        budget = default_budget(d)
    span = high - low
    start = time.perf_counter()

    population = [random_point(d, low, high, rng) for _ in range(pop_size)]
    scores = [f(x) for x in population]
    best_f = min(scores)
    best_x = population[scores.index(best_f)][:]
    history = [(f.count, best_f)]
    evals_to_target = f.count if best_f < TARGET else None
    generation = 0

    while f.count < budget:
        generation += 1
        # elitism: copy the best solutions unchanged
        order = sorted(range(pop_size), key=lambda i: scores[i])
        new_population = [population[i][:] for i in order[:elitism]]
        new_scores = [scores[i] for i in order[:elitism]]

        while len(new_population) < pop_size and f.count < budget:
            p1 = tournament(population, scores, k, rng)
            p2 = tournament(population, scores, k, rng)
            if rng.random() < pc:
                child = crossover(p1, p2, low, high, rng)
            else:
                child = p1[:]
            mutate(child, pm, mutation_size * span, low, high, rng)
            new_population.append(child)
            new_scores.append(f(child))

        if local_search is not None:
            # MA only: improve the best few solutions with hill climbing
            order = sorted(range(len(new_population)), key=lambda i: new_scores[i])
            for i in order[:ls_count]:
                if f.count >= budget:
                    break
                new_population[i], new_scores[i] = local_search(
                    new_population[i], new_scores[i], f, low, high, ls_steps, ls_size * span, rng, budget)

        population, scores = new_population, new_scores
        if len(population) < pop_size:  # the budget ran out in the middle of a generation
            pop_size = len(population)
        if min(scores) < best_f:
            best_f = min(scores)
            best_x = population[scores.index(best_f)][:]
        if evals_to_target is None and best_f < TARGET:
            evals_to_target = f.count
        history.append((f.count, best_f))
        if on_step is not None:
            on_step(generation, population, best_x, best_f)

    return {
        "algorithm": "MA" if local_search is not None else "GA",
        "function": name, "d": d, "seed": seed, "budget": budget,
        "best_f": best_f, "best_x": best_x, "success": best_f < TARGET,
        "evals": f.count, "evals_to_target": evals_to_target, "generations": generation,
        "time_s": time.perf_counter() - start, "history": history,
    }
