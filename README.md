# G57 P16 – Function Optimisation 

Repository: https://github.com/omarsaleh007/G57_P16_Function_Optimisation

The program minimises five benchmark functions from the SFU library (Sphere, Rosenbrock,
Rastrigin, Ackley and Griewank) with three algorithms written from scratch:

- **GA**: genetic algorithm (tournament selection, blend crossover, Gaussian mutation, elitism)
- **MA**: memetic algorithm (the same GA + first-improvement hill climbing on the best 5 solutions)
- **SA**: simulated annealing (one solution, geometric cooling); the extra algorithm for a 6-member group

All three get exactly the same number of fitness evaluations (5,000 × d), so the comparison is fair.

## Folders

```
src/       the code (run everything from here)
data/      functions.csv: the five test functions, ranges and known minima
results/   CSV results, tables/, figures/ and screenshots/ of the report
README.md  this file
requirements.txt
UserManual.pdf
```

## Install

Python 3.10 or newer (tested on Python 3.14 on Windows 11) (Tkinter is included with Python on Windows and macOS; on Ubuntu run
`sudo apt install python3-tk`). Then:

```
pip install -r requirements.txt
```

## Run

```
cd src
python main.py                       # the application (see UserManual.pdf)
python benchmark.py check            # code matches data/functions.csv; f = 0 at every minimum
python benchmark.py main             # main experiment: 600 runs, about 3-4 minutes
python benchmark.py pilot            # settings study (d = 10, seeds 101-105)
python benchmark.py memory           # peak memory per case (seeds 1-3, about 4 minutes)
python benchmark.py env              # save the computer details
python plots.py                      # tables and figures in ../results
python -m unittest test_functions    # 8 unit tests
```

## Files in src

| File | What it does |
|---|---|
| functions.py | the five functions, their ranges, the evaluation counter |
| ga.py | the genetic algorithm |
| ma.py | hill climbing and the memetic algorithm |
| sa.py | simulated annealing |
| benchmark.py | the experiments (writes results/*.csv) |
| plots.py | tables and figures (writes results/tables and results/figures) |
| gui.py, main.py | the Tkinter application |
| test_functions.py | unit tests |

## Settings (from Phase 1)

| Setting | Value |
|---|---|
| Budget | 5,000 × d fitness evaluations (d = 2, 5, 10, 20) |
| Population | 50 |
| Tournament size | 3 |
| Crossover rate | 0.9 (blend, a in [-0.25, 1.25] per variable) |
| Mutation | probability 0.1 per variable, normal step with SD = 10% of the range |
| Elitism | best 1 |
| MA hill climbing | best 5 per generation, 20 tries each, step SD = 1% of the range |
| SA | T0 = SD of f at 20 random points, T falls to T0 × 1e-6; step SD 10% → 0.1% of the range |
| Runs | seeds 1-10 per function, size and algorithm |
| Success | best f < 0.01 (all five functions have minimum 0) |

In `runs.csv` the column `generations` is the number of generations for GA and MA and the
number of accepted moves for SA.
