"""Unit tests. Run from the src folder:  python -m unittest test_functions"""
import unittest

from functions import DIMENSIONS, FUNCTIONS, best_point, get_function
from ga import run_ga
from ma import run_ma
from sa import run_sa


class TestFunctions(unittest.TestCase):
    def test_known_minimum_is_zero(self):
        """Every function gives (about) 0 at its known best point, in every size."""
        for name in FUNCTIONS:
            func = get_function(name)[0]
            for d in DIMENSIONS:
                self.assertAlmostEqual(func(best_point(name, d)), 0.0, places=12)

    def test_other_points_are_worse(self):
        """A point away from the minimum gives a value above 0."""
        for name in FUNCTIONS:
            func, low, high = get_function(name)
            self.assertGreater(func([high] * 5), 0.0)

    def test_hand_values(self):
        """Values worked out by hand."""
        self.assertEqual(get_function("Sphere")[0]([1, 2]), 5)
        self.assertEqual(get_function("Rosenbrock")[0]([0, 0]), 1)
        self.assertAlmostEqual(get_function("Rastrigin")[0]([1, 1]), 2.0)


class TestAlgorithms(unittest.TestCase):
    def test_budget_is_the_same_for_all(self):
        """GA, MA and SA all use exactly the same number of evaluations."""
        for run in (run_ga, run_ma, run_sa):
            result = run("Rastrigin", 5, seed=1, budget=3000)
            self.assertEqual(result["evals"], 3000)

    def test_same_seed_same_result(self):
        """A run can be repeated exactly with the same seed."""
        for run in (run_ga, run_ma, run_sa):
            a = run("Ackley", 3, seed=7, budget=2000)
            b = run("Ackley", 3, seed=7, budget=2000)
            self.assertEqual(a["best_f"], b["best_f"])

    def test_solution_stays_in_range(self):
        """The best solution is always inside the variable range."""
        for run in (run_ga, run_ma, run_sa):
            result = run("Griewank", 4, seed=2, budget=2000)
            func, low, high = get_function("Griewank")
            self.assertTrue(all(low <= v <= high for v in result["best_x"]))
            self.assertAlmostEqual(func(result["best_x"]), result["best_f"])

    def test_sphere_2d_is_solved(self):
        """All three algorithms solve the easiest case."""
        for run in (run_ga, run_ma, run_sa):
            self.assertTrue(run("Sphere", 2, seed=1)["success"])

    def test_best_never_gets_worse(self):
        """The best-so-far value in the history never goes up."""
        for run in (run_ga, run_ma, run_sa):
            values = [v for _, v in run("Rosenbrock", 5, seed=3, budget=5000)["history"]]
            self.assertTrue(all(b <= a for a, b in zip(values, values[1:])))


if __name__ == "__main__":
    unittest.main()
