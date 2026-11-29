import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from src.court_app import CourtApp, shot_geometry
from src.shot_selection import load_shots, fit_player, eligible_players


class TestCanvas(FigureCanvasAgg):
    def __init__(self, figure, master=None):
        super().__init__(figure)

    def get_tk_widget(self):
        return Mock()


class CourtTests(unittest.TestCase):
    def test_three_point_geometry(self):
        for point, value in [((0, 29), 2), ((0, 29.1), 3), ((22, 5), 2), ((22.1, 5), 3), ((0, 5.25), 2)]:
            self.assertEqual(shot_geometry(point, point)[2], value)
            self.assertEqual(shot_geometry(point, point)[1], 0)
        self.assertEqual(shot_geometry((0, 5.25), (3, 9.25))[:2], (0, 5))

    def test_three_shots_and_analysis_tabs(self):
        path = Path(__file__).resolve().parents[1] / 'data/shot_logs.csv'
        if not path.exists():
            self.skipTest('NBA CSV is required')
        app = CourtApp.__new__(CourtApp)
        app.shots = load_shots(path)
        app.names = eligible_players(app.shots)[:8]
        app.name = 'stephen curry'
        app.model, app.metrics = fit_player(app.shots, app.name)
        app.models = {app.name: (app.model, app.metrics)}
        app.figure = Figure(figsize=(10, 6))
        app.canvas = FigureCanvasAgg(app.figure)
        app.status, app.simulation, app.simulate = Mock(), Mock(), Mock()
        app.root, app.selection = Mock(), Mock()
        app.selection.current.return_value = 0
        app.locations, app.active = [], True
        app.render_court()
        app.figure.savefig('examples/interactive_court.png')
        for x, y in [(0, 12.25), (2, 12.25), (0, 29.25), (5, 29.25), (0, 21.25), (7, 21.25)]:
            app.click(SimpleNamespace(inaxes=app.ax, button=1, xdata=x, ydata=y))
        self.assertFalse(app.active)
        self.assertEqual(len(app.results), 3)
        app.figure.savefig('examples/interactive_results.png')
        window = Mock()
        notebook = Mock()
        with patch('src.court_app.tk.Toplevel', return_value=window), patch('src.court_app.ttk.Label'), patch('src.court_app.ttk.Frame'), patch('src.court_app.ttk.Notebook', return_value=notebook), patch('src.court_app.FigureCanvasTkAgg', TestCanvas):
            app.show_analysis()
        self.assertEqual(notebook.add.call_count, 5)
        self.assertEqual(len(app.models), 8)
        for i, canvas in enumerate(window.canvases):
            canvas.figure.savefig(f'examples/analysis_{i+1}.png')
        self.assertEqual(len(window.canvases[2].figure.axes[0].lines), 8)
        app.simulate_shots()
        app.simulation.set.assert_called()
        app.undo_click()
        self.assertTrue(app.active)
        self.assertEqual(len(app.locations), 5)


if __name__ == '__main__':
    unittest.main()
