"""Runs the experiments of the report and saves the results as CSV files in ../results.

Commands (run from the src folder):
    python benchmark.py check   compare the functions with data/functions.csv and check f = 0 at each minimum
    python benchmark.py main    5 functions x 4 sizes x 3 algorithms x 10 seeds (600 runs)
    python benchmark.py pilot   sensitivity study of two settings (seeds 101-105)
    python benchmark.py memory  peak memory of every case (seeds 1-3, measured separately)
    python benchmark.py env     save the computer and Python details
"""
import csv
import os
import platform
import sys
import tracemalloc

from functions import DIMENSIONS, FUNCTIONS, best_point, default_budget, get_function
from ga import run_ga
from ma import run_ma
from sa import run_sa

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
ALGORITHMS = {"GA": run_ga, "MA": run_ma, "SA": run_sa}
SEEDS = range(1, 11)
FIELDS = ["algorithm", "function", "d", "seed", "budget", "best_f", "success",
          "evals", "evals_to_target", "generations", "time_s", "setting"]
CHECKPOINTS = 20   # best f is saved at 5%, 10%, ..., 100% of the budget


def best_at(history, evals):
    """Return the best f found within the first `evals` evaluations."""
    best = history[0][1]
    for count, value in history:
        if count > evals:
            break
        best = value
    return best


def save_rows(filename, rows, fields):
    """Write a list of dicts to a CSV file in the results folder."""
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, filename), "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("saved", filename, len(rows), "rows")


def check():
    """Check the code against data/functions.csv, then print f at every known minimum (all must be about 0)."""
    with open(os.path.join(RESULTS, "..", "data", "functions.csv")) as file:
        for row in csv.DictReader(file):
            func, low, high, best_x = FUNCTIONS[row["name"]]
            same = (low, high, best_x) == (float(row["low"]), float(row["high"]), float(row["x_star"]))
            print(f"{row['name']:10s} range and x* match data/functions.csv:", "OK" if same else "WRONG")
    for name in FUNCTIONS:
        func = get_function(name)[0]
        for d in DIMENSIONS:
            value = func(best_point(name, d))
            print(f"{name:10s} d={d:2d}  f(x*) = {value:.2e}", "OK" if value < 1e-12 else "WRONG")


def main_experiment():
    """Run every algorithm on every function and size with seeds 1-10, same budget."""
    rows, curves = [], []
    for name in FUNCTIONS:
        for d in DIMENSIONS:
            for algorithm, run in ALGORITHMS.items():
                for seed in SEEDS:
                    result = run(name, d, seed=seed)
                    result["setting"] = "default"
                    rows.append(result)
                    for c in range(1, CHECKPOINTS + 1):
                        evals = result["budget"] * c // CHECKPOINTS
                        curves.append({"algorithm": algorithm, "function": name, "d": d, "seed": seed,
                                       "evals": evals, "best_f": best_at(result["history"], evals)})
                print(f"{name} d={d} done")
    save_rows("runs.csv", rows, FIELDS)
    save_rows("curves.csv", curves, ["algorithm", "function", "d", "seed", "evals", "best_f"])


def pilot():
    """Try other values of the GA mutation size and the MA hill-climbing step size.

    Uses d = 10 and seeds 101-105, which are not used in the main experiment.
    """
    rows = []
    for name in FUNCTIONS:
        for seed in range(101, 106):
            for size in [0.01, 0.05, 0.1, 0.2]:
                result = run_ga(name, 10, seed=seed, mutation_size=size)
                result["setting"] = f"mutation_size={size}"
                rows.append(result)
            for size in [0.001, 0.01, 0.05]:
                result = run_ma(name, 10, seed=seed, ls_size=size)
                result["setting"] = f"ls_size={size}"
                rows.append(result)
        print(name, "done")
    save_rows("pilot.csv", rows, FIELDS)


def memory():
    """Peak Python memory (tracemalloc) of each algorithm, function and size, seeds 1-3.

    Measured in separate runs because tracemalloc slows the code down.
    """
    rows = []
    for name in FUNCTIONS:
        for d in DIMENSIONS:
            for algorithm, run in ALGORITHMS.items():
                for seed in (1, 2, 3):
                    tracemalloc.start()
                    run(name, d, seed=seed)
                    peak = tracemalloc.get_traced_memory()[1]
                    tracemalloc.stop()
                    rows.append({"algorithm": algorithm, "function": name, "d": d, "seed": seed,
                                 "peak_mb": round(peak / 1e6, 4)})
        print(name, "done")
    save_rows("memory.csv", rows, ["algorithm", "function", "d", "seed", "peak_mb"])


def ram_gb():
    """Total RAM in GB (Windows only; 'unknown' elsewhere)."""
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("free", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                        ("c", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong), ("f", ctypes.c_ulonglong)]
        status = Status()
        status.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return f"{status.total / 2 ** 30:.1f} GB"
    except Exception:
        return "unknown"


def environment():
    """Save the details of the computer used for the experiments."""
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "environment.txt"), "w") as file:
        file.write(f"Python {sys.version.split()[0]}\n")
        file.write(f"{platform.system()} {platform.release()} ({platform.machine()})\n")
        file.write(f"Processor: {platform.processor() or 'unknown'}, CPU count: {os.cpu_count()}\n")
        file.write(f"RAM: {ram_gb()}\n")
        for lib in ("matplotlib", "pandas", "scipy", "numpy"):
            try:
                file.write(f"{lib} {__import__(lib).__version__}\n")
            except ImportError:
                file.write(f"{lib} not installed\n")
        file.write(f"Budget: {', '.join(f'd={d}: {default_budget(d)}' for d in DIMENSIONS)} evaluations\n")
    print("saved environment.txt")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "main"
    commands = {"check": check, "main": main_experiment, "pilot": pilot, "memory": memory, "env": environment}
    if command not in commands:
        print(__doc__)
    else:
        commands[command]()
