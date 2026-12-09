"""Tkinter window: choose a function, size and algorithm, watch the search and compare.

The solver runs in a separate thread. It puts its progress in a queue, and the
window reads the queue every 40 ms, so the window never freezes (Lab-style
"producer / consumer").
"""
import csv
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from functions import FUNCTIONS, default_budget, get_function
from ga import run_ga
from ma import run_ma
from sa import run_sa

ALGORITHMS = {"GA": run_ga, "MA": run_ma, "SA": run_sa}
COLOURS = {"GA": "#257de0", "MA": "#f47230", "SA": "#00b894"}


class StopRun(Exception):
    """Raised inside a run when the user presses Stop."""


def number(text, name, low, high, whole=True):
    """Turn the text of a box into a number, or raise ValueError with a clear message."""
    try:
        value = int(text) if whole else float(text)
    except ValueError:
        raise ValueError(f"{name} must be a {'whole ' if whole else ''}number.")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return value


class App:
    def __init__(self, root):
        """Build the window: settings on the left, plots on the right, result box below."""
        self.root = root
        root.title("Function Optimisation - GA, MA and SA  (Group 57, Project 16)")
        self.queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.worker = None
        self.snapshots = []   # (step, population, best_f) of the last run, for the slider
        self.results = []     # every finished run, for Export CSV

        left = ttk.Frame(root, padding=8)
        left.pack(side="left", fill="y")
        self.boxes = {}
        settings = [("Function", "Rastrigin"), ("Variables d", "2"), ("Algorithm", "MA"), ("Seed", "1"),
                    ("Budget (evaluations)", "auto"), ("Population", "50"), ("Mutation rate pm", "0.1"),
                    ("Mutation size (share of range)", "0.1"), ("Runs per algorithm (Compare)", "5")]
        for row, (label, default) in enumerate(settings):
            ttk.Label(left, text=label).grid(row=row, column=0, sticky="w", pady=2)
            if label in ("Function", "Algorithm"):
                values = list(FUNCTIONS) if label == "Function" else list(ALGORITHMS)
                box = ttk.Combobox(left, values=values, width=12, state="readonly")
                box.set(default)
            else:
                box = ttk.Entry(left, width=14)
                box.insert(0, default)
            box.grid(row=row, column=1, pady=2)
            self.boxes[label] = box

        buttons = ttk.Frame(left)
        buttons.grid(row=len(settings), column=0, columnspan=2, pady=8)
        ttk.Button(buttons, text="Run", command=self.run).pack(side="left")
        ttk.Button(buttons, text="Stop", command=self.stop_flag.set).pack(side="left")
        ttk.Button(buttons, text="Compare", command=self.compare).pack(side="left")
        ttk.Button(buttons, text="Export CSV...", command=self.export).pack(side="left")

        ttk.Label(left, text="Generation shown").grid(row=len(settings) + 1, column=0, sticky="w")
        self.slider = tk.Scale(left, from_=0, to=0, orient="horizontal", length=180, command=self.show_snapshot)
        self.slider.grid(row=len(settings) + 1, column=1)
        self.status = ttk.Label(left, text="Choose the settings and press Run.", wraplength=300)
        self.status.grid(row=len(settings) + 2, column=0, columnspan=2, sticky="w")
        self.text = tk.Text(left, width=44, height=16, font=("Courier", 9))
        self.text.grid(row=len(settings) + 3, column=0, columnspan=2, pady=6)

        self.figure = Figure(figsize=(9, 4.3))
        self.space = self.figure.add_subplot(1, 2, 1)
        self.curve = self.figure.add_subplot(1, 2, 2)
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(side="right", fill="both", expand=True)
        self.root.after(40, self.update)

    def read_settings(self):
        """Read and check every box. Returns a dict, or shows an error and returns None."""
        try:
            name = self.boxes["Function"].get()
            d = number(self.boxes["Variables d"].get(), "Variables d", 1, 50)
            budget_text = self.boxes["Budget (evaluations)"].get().strip().lower()
            budget = default_budget(d) if budget_text == "auto" else number(budget_text, "Budget", 100, 1000000)
            return {
                "name": name, "d": d, "budget": budget,
                "algorithm": self.boxes["Algorithm"].get(),
                "seed": number(self.boxes["Seed"].get(), "Seed", 0, 10 ** 9),
                "pop_size": number(self.boxes["Population"].get(), "Population", 4, 1000),
                "pm": number(self.boxes["Mutation rate pm"].get(), "Mutation rate pm", 0, 1, whole=False),
                "mutation_size": number(self.boxes["Mutation size (share of range)"].get(), "Mutation size", 0.0001, 1, whole=False),
                "runs": number(self.boxes["Runs per algorithm (Compare)"].get(), "Runs per algorithm", 1, 30),
            }
        except ValueError as error:
            messagebox.showerror("Wrong input", str(error))
            return None

    def start(self, job):
        """Start a job in a worker thread, unless one is already running."""
        if self.worker is not None and self.worker.is_alive():
            messagebox.showinfo("Busy", "A run is still going: press Stop or wait.")
            return
        self.stop_flag.clear()
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def one_run(self, s, algorithm, seed, on_step=None):
        """Run one algorithm with the settings s (GA settings are ignored by SA)."""
        if algorithm == "SA":
            return run_sa(s["name"], s["d"], seed=seed, budget=s["budget"], on_step=on_step)
        return ALGORITHMS[algorithm](s["name"], s["d"], seed=seed, budget=s["budget"], on_step=on_step,
                                     pop_size=s["pop_size"], pm=s["pm"], mutation_size=s["mutation_size"])

    def run(self):
        """Run button: one run of the chosen algorithm, shown live."""
        s = self.read_settings()
        if s is None:
            return
        self.snapshots = []
        self.slider.config(to=0)

        def on_step(step, population, best_x, best_f):
            if self.stop_flag.is_set():
                raise StopRun()
            points = [p[:2] for p in population] if s["d"] == 2 else None
            self.queue.put(("step", (step, points, best_x[:], best_f)))

        def job():
            try:
                result = self.one_run(s, s["algorithm"], s["seed"], on_step)
                self.queue.put(("done", result))
            except StopRun:
                self.queue.put(("status", "Stopped."))

        self.status.config(text=f"Running {s['algorithm']} on {s['name']} (d = {s['d']}) ...")
        self.start(job)

    def compare(self):
        """Compare button: GA, MA and SA with seeds 1..runs, same function, size and budget."""
        s = self.read_settings()
        if s is None:
            return

        def job():
            table = {}
            for algorithm in ALGORITHMS:
                table[algorithm] = []
                for seed in range(1, s["runs"] + 1):
                    if self.stop_flag.is_set():
                        self.queue.put(("status", "Stopped."))
                        return
                    result = self.one_run(s, algorithm, seed)
                    table[algorithm].append(result)
                    self.queue.put(("status", f"Compare: {algorithm} run {seed} of {s['runs']} done"))
            self.queue.put(("compare", (s, table)))

        self.status.config(text="Comparing GA, MA and SA ...")
        self.start(job)

    def update(self):
        """Read the messages of the worker thread (called every 40 ms)."""
        latest = None
        try:
            while True:
                kind, data = self.queue.get_nowait()
                if kind == "step":
                    self.snapshots.append(data)
                    latest = data
                elif kind == "done":
                    self.show_result(data)
                elif kind == "compare":
                    self.show_comparison(*data)
                else:
                    self.status.config(text=data)
        except queue.Empty:
            pass
        if latest is not None:
            self.slider.config(to=len(self.snapshots) - 1)
            self.slider.set(len(self.snapshots) - 1)
            self.draw(latest)
        self.root.after(40, self.update)

    def draw(self, snapshot):
        """Draw the population on the contour plot (d = 2) and the convergence curve."""
        step, points, best_x, best_f = snapshot
        name = self.boxes["Function"].get()
        self.space.clear()
        if points is not None:
            func, low, high = get_function(name)
            xs = [low + (high - low) * i / 59 for i in range(60)]
            self.space.contourf(xs, xs, [[func([x, y]) for x in xs] for y in xs], levels=25, cmap="viridis")
            self.space.scatter([p[0] for p in points], [p[1] for p in points], s=14, color="white", edgecolor="black")
            self.space.scatter([best_x[0]], [best_x[1]], s=60, color="red", marker="*")
            self.space.set_title(f"{name}: population at step {step}", fontsize=9)
        else:
            self.space.bar(range(1, len(best_x) + 1), best_x, color="#257de0")
            self.space.set_title("Best solution: value of each variable", fontsize=9)
        self.curve.clear()
        upto = [s for s in self.snapshots if s[0] <= step]
        self.curve.plot([s[0] for s in upto], [max(s[3], 1e-16) for s in upto], color="#f47230")
        self.curve.set_yscale("log")
        self.curve.set_xlabel("generation (SA: every 50 evaluations)")
        self.curve.set_title(f"Best f so far = {best_f:.3g}", fontsize=9)
        self.canvas.draw_idle()

    def show_snapshot(self, value):
        """The slider moved: show that generation of the last run."""
        index = int(value)
        if 0 <= index < len(self.snapshots) and not (self.worker and self.worker.is_alive()):
            self.draw(self.snapshots[index])

    def show_result(self, r):
        """Write the result of a single run in the text box."""
        self.results.append(r)
        self.text.delete("1.0", "end")
        lines = [f"Algorithm   : {r['algorithm']}", f"Function    : {r['function']}  (d = {r['d']})",
                 f"Seed        : {r['seed']}", f"Best f      : {r['best_f']:.6g}",
                 f"Success     : {'YES' if r['success'] else 'NO'} (target f < 0.01)",
                 f"Evaluations : {r['evals']} of {r['budget']}",
                 f"Reached 0.01: {r['evals_to_target'] or '-'} evaluations",
                 f"Time        : {1000 * r['time_s']:.1f} ms", "Best x      :"]
        lines += [f"  x{i + 1} = {v:.5f}" for i, v in enumerate(r["best_x"][:10])]
        if r["d"] > 10:
            lines.append(f"  ... ({r['d'] - 10} more)")
        self.text.insert("end", "\n".join(lines))
        self.status.config(text="Finished. Move the slider to look at earlier generations.")

    def show_comparison(self, s, table):
        """Show the comparison table and the best-so-far curves of the three algorithms."""
        self.text.delete("1.0", "end")
        self.text.insert("end", f"{s['name']}, d = {s['d']}, budget {s['budget']}, {s['runs']} runs\n\n")
        self.text.insert("end", f"{'Alg':4}{'Succ%':>6}{'Mean f':>11}{'Best f':>11}{'Worst f':>11}\n")
        self.curve.clear()
        self.space.clear()
        for algorithm, runs in table.items():
            values = [r["best_f"] for r in runs]
            success = 100 * sum(r["success"] for r in runs) / len(runs)
            self.text.insert("end", f"{algorithm:4}{success:6.0f}{sum(values) / len(values):11.3g}"
                                    f"{min(values):11.3g}{max(values):11.3g}\n")
            self.results.extend(runs)
            for i, r in enumerate(runs):
                self.curve.plot([h[0] for h in r["history"]], [max(h[1], 1e-16) for h in r["history"]],
                                color=COLOURS[algorithm], alpha=0.7, label=algorithm if i == 0 else None)
            self.space.boxplot([max(v, 1e-16) for v in values], positions=[list(table).index(algorithm) + 1])
        self.space.set_xticks([1, 2, 3], list(table))
        self.space.set_yscale("log")
        self.space.set_title("Final best f of each run", fontsize=9)
        self.curve.set_yscale("log")
        self.curve.set_xlabel("fitness evaluations")
        self.curve.set_title("Best f so far (one line per run)", fontsize=9)
        self.curve.legend()
        self.canvas.draw_idle()
        self.status.config(text="Comparison finished.")

    def export(self):
        """Save every finished run of this session as a CSV file."""
        if not self.results:
            messagebox.showinfo("Nothing to save", "Run or compare first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            fields = ["algorithm", "function", "d", "seed", "budget", "best_f", "success",
                      "evals", "evals_to_target", "time_s"]
            with open(path, "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(self.results)
            self.status.config(text=f"Saved {path}")


def run_app():
    """Open the window."""
    root = tk.Tk()
    App(root)
    root.mainloop()
