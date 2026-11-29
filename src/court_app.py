"""Run with python -m src.court_app --csv data/shot_logs.csv."""
import argparse
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Arc, Circle, Rectangle
from src.shot_selection import load_shots, eligible_players, fit_player, compare, shot_mix, interpolated_rates, expected_points_check


def shot_geometry(shooter, defender):
    distance = float(np.hypot(shooter[0], shooter[1] - 5.25))
    defense = float(np.linalg.norm(np.asarray(shooter) - np.asarray(defender)))
    points = 3 if abs(shooter[0]) > 22 or (shooter[1] >= 5.25 and distance > 23.75) else 2
    return distance, defense, points


def draw_court(ax):
    ax.set(xlim=(-26, 26), ylim=(-1, 48), aspect="equal")
    ax.axis("off")
    style = dict(fill=False, color="#26394b", linewidth=1.5)
    ax.add_patch(Rectangle((-25, 0), 50, 47, **style))
    ax.add_patch(Rectangle((-8, 0), 16, 19, **style))
    ax.add_patch(Arc((0, 19), 12, 12, theta1=0, theta2=180, **style))
    ax.add_patch(Arc((0, 19), 12, 12, theta1=180, theta2=360, linestyle="--", **style))
    ax.add_patch(Arc((0, 5.25), 8, 8, theta1=0, theta2=180, **style))
    ax.add_patch(Circle((0, 5.25), .75, **style))
    ax.plot([-3, 3], [4, 4], color="#26394b", linewidth=2)
    join = 5.25 + np.sqrt(23.75**2 - 22**2)
    angle = np.degrees(np.arccos(22 / 23.75))
    ax.add_patch(Arc((0, 5.25), 47.5, 47.5, theta1=angle, theta2=180-angle, **style))
    for x in [-22, 22]:
        ax.plot([x, x], [0, join], color="#26394b")
    ax.add_patch(Arc((0, 47), 12, 12, theta1=180, theta2=360, **style))
    ax.text(0, 44, "HALF COURT", ha="center", color="#687782", fontsize=9)


class CourtApp:
    def __init__(self, root, shots):
        self.root, self.shots = root, shots
        self.names = eligible_players(shots)[:8]
        if len(self.names) < 4:
            raise ValueError("At least four eligible players are required")
        self.models = {}
        self.root.title("NBA Shot Selection")
        self.root.geometry("1100x820")
        self.header = ttk.Frame(root, padding=12)
        self.header.pack(fill="x")
        ttk.Label(self.header, text="Select your player:").pack(side="left")
        self.selection = ttk.Combobox(self.header, values=[n.title() for n in self.names], state="readonly", width=25)
        self.selection.current(0)
        self.selection.pack(side="left", padx=10)
        ttk.Button(self.header, text="Start three shots", command=self.start).pack(side="left")
        counts = shots.attrs["cleaning"]
        ttk.Label(root, text=f"CSV: {counts['loaded']:,} loaded | {counts['removed']:,} removed | {counts['valid']:,} valid records", padding=5).pack()
        self.status = tk.StringVar(value="Choose a player, then press Start three shots.")
        ttk.Label(root, textvariable=self.status, padding=10).pack()
        self.figure = Figure(figsize=(10, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.click)
        self.controls = ttk.Frame(root, padding=10)
        self.controls.pack(fill="x")
        self.undo = ttk.Button(self.controls, text="Undo placement", command=self.undo_click, state="disabled")
        self.undo.pack(side="left")
        self.simulate = ttk.Button(self.controls, text="Simulate 100 shots per option", command=self.simulate_shots, state="disabled")
        self.simulate.pack(side="left", padx=15)
        ttk.Button(self.controls, text="Player analysis", command=self.show_analysis).pack(side="left")
        self.simulation = tk.StringVar(value="")
        ttk.Label(root, textvariable=self.simulation, padding=10).pack()
        self.locations = []
        self.active = False

    def start(self):
        self.name = self.names[self.selection.current()]
        if self.name not in self.models:
            self.models[self.name] = fit_player(self.shots, self.name)
        self.model, self.metrics = self.models[self.name]
        self.locations = []
        self.active = True
        self.simulation.set("")
        self.simulate.config(state="disabled")
        self.undo.config(state="normal")
        self.render_court()

    def render_court(self):
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        draw_court(self.ax)
        for i, point in enumerate(self.locations):
            self.ax.scatter(*point, c="#d87820" if i % 2 == 0 else "#2b6b9c", s=85, zorder=5)
            self.ax.annotate(f"{'S' if i % 2 == 0 else 'D'}{i//2+1}", point, xytext=(7, 5), textcoords="offset points")
        self.status.set(f"{self.name.title()} | Shot {len(self.locations)//2+1} of 3: click the {'shooter' if len(self.locations)%2 == 0 else 'defender'} location.")
        self.canvas.draw_idle()

    def click(self, event):
        if not self.active or event.inaxes != self.ax or event.button != 1:
            return
        if event.xdata is None or not (-25 < event.xdata < 25 and 0 < event.ydata < 47):
            return
        self.locations.append((event.xdata, event.ydata))
        if len(self.locations) == 6:
            self.active = False
            self.show_results()
        else:
            self.render_court()

    def undo_click(self):
        if self.locations:
            self.locations.pop()
            self.active = True
            self.simulate.config(state="disabled")
            self.simulation.set("")
            self.render_court()

    def show_results(self):
        choices = [shot_geometry(self.locations[i], self.locations[i+1]) for i in range(0, 6, 2)]
        self.results = compare(self.model, choices)
        self.figure.clear()
        chart = self.figure.add_subplot(211)
        values = self.results.expected_points.to_numpy()
        best = int(np.argmax(values))
        chart.bar(self.results.shot, values, color=["#d87820" if i == best else "#2b6b9c" for i in range(3)])
        chart.set(ylabel="Expected points per attempt", ylim=(0, max(values)*1.25))
        for i, value in enumerate(values):
            chart.text(i, value+.025, f"{value:.3f}", ha="center")
        table_ax = self.figure.add_subplot(212)
        table_ax.axis("off")
        rows = [[r.shot, f"{r.SHOT_DIST:.2f} ft", f"{r.CLOSE_DEF_DIST:.2f} ft", int(r.PTS_TYPE), f"{r.make_probability:.1%}", f"{r.expected_points:.3f}"] for _, r in self.results.iterrows()]
        table = table_ax.table(cellText=rows, colLabels=["Shot", "Shot distance", "Defender distance", "Value", "Make chance", "Expected points"], loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        self.figure.tight_layout(pad=3)
        self.status.set(f"{self.name.title()}: Shot {best+1} has the highest expected points. Test Brier error: {self.metrics['brier_error']:.4f}.")
        self.simulate.config(state="normal")
        self.canvas.draw_idle()

    def show_analysis(self):
        window = tk.Toplevel(self.root)
        window.title("Player analysis and proposal checks")
        window.geometry("1100x800")
        loading = ttk.Label(window, text="Fitting separate player models and measuring held-out error...", padding=12)
        loading.pack()
        window.update_idletasks()
        for name in self.names:
            if name not in self.models:
                self.models[name] = fit_player(self.shots, name)
        loading.destroy()
        notebook = ttk.Notebook(window)
        notebook.pack(fill="both", expand=True)
        window.canvases = []
        def tab(title):
            frame = ttk.Frame(notebook)
            notebook.add(frame, text=title)
            figure = Figure(figsize=(10, 6), dpi=100)
            canvas = FigureCanvasTkAgg(figure, master=frame)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            window.canvases.append(canvas)
            return figure, canvas
        figure, canvas = tab("Shot frequency")
        ax = figure.add_subplot(111)
        bottom = np.zeros(len(self.names))
        for category in ["2-point shot <10 ft", "2-point shot >=10 ft", "3-point shot"]:
            shares = np.array([shot_mix(self.shots, n).loc[category, "share"] * 100 for n in self.names])
            ax.bar([n.title() for n in self.names], shares, bottom=bottom, label=category)
            bottom += shares
        ax.set(ylabel="Percent of player's observed attempts", ylim=(0, 115), title="How often each player takes each type of shot")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize=8)
        figure.tight_layout(pad=3)
        canvas.draw()
        figure, canvas = tab("Interpolation")
        ax = figure.add_subplot(111)
        for name in self.names:
            observed, grid, values = interpolated_rates(self.shots, name)
            if len(grid):
                line, = ax.plot(grid, values*100, label=name.title())
                ax.scatter(observed.index, observed.rate*100, color=line.get_color(), s=15)
        ax.set(xlabel="Basket distance (ft)", ylabel="Observed make rate (%)", ylim=(0, 100), title="Linear interpolation of observed bins (at least 10 attempts per bin)")
        ax.legend(fontsize=8)
        figure.text(.5, .02, "Graph only: interpolated values never enter regression training or predictions.", ha="center", fontsize=9)
        figure.tight_layout(rect=(0, .06, 1, 1))
        canvas.draw()
        figure, canvas = tab("Player predictions")
        ax = figure.add_subplot(111)
        if len(self.locations) == 6:
            choices = [shot_geometry(self.locations[i], self.locations[i+1]) for i in range(0, 6, 2)]
            for name in self.names:
                result = compare(self.models[name][0], choices)
                ax.plot([1, 2, 3], result.expected_points, marker="o", label=name.title())
            ax.set(xticks=[1, 2, 3], xlabel="Entered shot option", ylabel="Predicted expected points", title="Same three shot and defender positions, separate player models")
            ax.set_ylim(bottom=0)
            ax.legend(fontsize=8)
        else:
            ax.axis("off")
            ax.text(.5, .5, "Complete three shots, then reopen Player analysis to compare predictions.", ha="center", wrap=True)
        figure.tight_layout(pad=3)
        canvas.draw()
        figure, canvas = tab("Held-out errors")
        ax = figure.add_subplot(111)
        ax.axis("off")
        rows = [[n.title(), m["valid_shots"], m["training_shots"], m["test_shots"], f"{m['brier_error']:.4f}", f"{m['probability_mae']:.4f}"] for n, (_, m) in self.models.items()]
        table = ax.table(cellText=rows, colLabels=["Player", "Valid", "Train", "Test", "Brier error", "Probability MAE"], colWidths=[.28, .12, .12, .12, .17, .19], cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        ax.set_title("20% held out before fitting each model; lower error is better")
        canvas.draw()
        figure, canvas = tab("10-shot check")
        ax = figure.add_subplot(111)
        ax.axis("off")
        name = getattr(self, "name", self.names[self.selection.current()])
        check = expected_points_check(self.shots, name, self.models[name][0])
        rows = [[i+1, f"{r.expected_points:.6f}", f"{r.separate_expected_points:.6f}", f"{r.absolute_difference:.2e}"] for i, r in check.iterrows()]
        table = ax.table(cellText=rows, colLabels=["Observed shot", "Program EP", "Separate calculation", "Absolute difference"], cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.8)
        passed = bool((check.absolute_difference <= .001).all())
        ax.set_title(f"{name.title()}: 10 observed attempts | {'PASS' if passed else 'FAIL'} | tolerance 0.001")
        canvas.draw()

    def simulate_shots(self):
        rng = np.random.default_rng()
        made = rng.binomial(100, self.results.make_probability.to_numpy())
        points = made * self.results.PTS_TYPE.to_numpy()
        self.simulation.set("Random trial: " + " | ".join(f"Shot {i+1}: {made[i]}/100 made, {points[i]} points ({points[i]/100:.2f}/attempt)" for i in range(3)) + "\nRandom results vary; the model's expected points stay the same.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/shot_logs.csv")
    args = parser.parse_args()
    root = tk.Tk()
    try:
        shots = load_shots(args.csv)
        app = CourtApp(root, shots)
    except (ValueError, OSError) as error:
        messagebox.showerror("Cannot load NBA data", str(error))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
