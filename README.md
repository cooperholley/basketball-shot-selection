# Numerical optimization of basketball shot selection under defensive pressure

A Python program with an interactive Matplotlib window and a command-line interface that compares two or more shot choices for one NBA player. It learns a separate make-probability model from that player's observed shots, estimates points for each entered option, and recommends the option with the highest expected points. This is a course project, not a coaching recommendation.

Cooper Holley, ECEN 4293

## Data

Download the **NBA shot logs** 2014-15 CSV from [DanB's Kaggle dataset](https://www.kaggle.com/dansbecker/nba-shot-logs) and place it at `data/shot_logs.csv`. The program expects `player_name`, `SHOT_DIST`, `CLOSE_DEF_DIST`, `PTS_TYPE`, and `SHOT_RESULT`. The data source describes its license as **unknown**, so the CSV is excluded from this repository. The example output in this repository was produced using 128,069 rows from this dataset, retrieved from [a public GitHub mirror](https://github.com/tanmaychk/EDA-NBA-shot_logs) for verification. The source CSV is not included.

## Interactive court

Run `python -m src.court_app --csv data/shot_logs.csv` from the project folder after installing the requirements below. Select a player from the dropdown and press Start three shots. Click the shooter location, then the defender location, for each of three options. The results screen compares expected points, basket distance, defender distance, shot value, and make probability. Undo placement lets you correct the last point. Start three shots resets the session for the selected player.

The optional simulation samples 100 attempts per option using each model probability. Random trial averages vary and do not replace the calculated expected points. The model uses defender distance only, so direction has no effect. A clicked point represents the shooter position, not the entire foot. Exactly on the three-point boundary counts as two points. The drawing uses NBA half-court dimensions in feet with simplified line thickness.

Tkinter supplies the dropdown and window; Matplotlib draws the court, handles clicks, and shows results. Python from python.org normally includes Tkinter on Windows. Linux may require the operating system package `python3-tk`. A desktop display is required; this app does not open inside a notebook.

The window reports loaded, removed, and valid record counts. Press **Player analysis** to open five tabs:

- **Shot frequency:** each player's share of short twos, long twos, and threes.
- **Interpolation:** observed make rates in four-foot distance bins connected by linear interpolation. At least ten attempts are required per bin. These values are only for the graph.
- **Player predictions:** the same three selected shot situations scored by all eight separate player models. Complete the shots before opening this tab.
- **Held-out errors:** training/test counts, Brier error, and probability MAE for all eight players.
- **10-shot check:** the model's output compared with a separate calculation from the fitted regression coefficients for ten actual attempts. Every absolute difference must be at most 0.001.

## Install and run

```bash
python -m venv .venv
# Activate .venv in your operating system, then:
pip install -r requirements.txt
python -m src.court_app --csv data/shot_logs.csv
```

For the optional command-line interface, run `python -m src.shot_selection --csv data/shot_logs.csv`. Pick a player by number, then enter two or more shots. Each shot needs basket distance in feet, closest defender distance in feet, and a value of 2 or 3. Press Enter at the next shot-distance prompt to finish. Example without prompts:

```bash
python -m src.shot_selection --csv data/shot_logs.csv --player "stephen curry" --shots data/example_shots.json
```

The program prints the cleaning count, up to eight selectable players, the chosen player's shot mix, held-out prediction error, each shot's probability and expected points, and the recommendation. `outputs/shot_comparison.png` shows the entered choices. `outputs/players_by_distance.png` compares the four most frequent eligible players using observed shot bins connected by linear interpolation. `outputs/held_out_errors.csv` reports error for all eight displayed players. The `examples/` folder contains a checked sample run, including the two plots and CSV reports. The original CSV is necessary to rerun the analysis; sample shot choices alone do not train the model.

## Numerical methods

- Player-specific logistic regression estimates the probability of a made shot from basket distance and defender distance. The fit uses observed attempts only.
- A fixed 80/20 stratified split separates training and test attempts. Brier error is the average squared difference between the probability and the actual result. The report also contains probability mean absolute error and accuracy.
- For the comparison graph, observed attempts are grouped into four-foot distance bins. Only bins with at least ten attempts appear. Linear interpolation connects the observed bin percentages between their first and last supported bins. These plotted percentages never enter regression training or shot recommendations.
- Expected points = predicted make probability x shot value. The option with the largest result wins; exact ties favor the first entered shot.

This is a conditional historical estimate using two distance variables. It does not account for a defender's identity, shot clock, game context, or whether an entered distance and shot value form a realistic on-court shot. Estimates far outside observed player situations can be unreliable. The Kaggle log ends before the full NBA season concluded, so the results do not describe all 2014-15 attempts.

## Proposal requirement checklist

| # | Requirement | Where to check |
|---|---|---|
| 1 | Load and filter CSV, report valid rows | Window cleaning-count label, `load_shots`, invalid-row test |
| 2 | At least four players with 200 valid attempts | Player dropdown, `eligible_players`, dataset test |
| 3 | Separate regression trained on each player's own shots | `fit_player`, Player analysis / Held-out errors |
| 4 | Interpolate observed make rates for graphs only | Player analysis / Interpolation; `features` reads only observed distances |
| 5 | At least two valid shot inputs and probabilities in [0,1] | `ask_choices`, `compare`, invalid-input tests |
| 6 | Ten observed examples within 0.001 of separate calculation | Player analysis / 10-shot check; independent coefficient-based test |
| 7 | Highest expected-points option and result graph | Results screen recommendation and bar chart |
| 8 | Held-out error for each displayed player | Player analysis / Held-out errors; `fit_player` |

Run the tests after adding the dataset:

```bash
python -m unittest discover -s tests -v
```

## Example result

For Stephen Curry and choices `(7 ft, 2 ft defender, 2 points)`, `(24 ft, 5 ft defender, 3 points)`, and `(16 ft, 7 ft defender, 2 points)`, the historical model gave expected points 1.138, 1.213, and 1.146. It recommended shot 2. The 194-shot test set produced Brier error 0.2325. These numbers depend on this exact input data and fixed split.

## Presentation

The [current presentation](https://chatgpt.com/space/page_ace0f79bcc1c819183f0eeefb2f7a3ad) contains seven main slides and one hidden sources slide, with speaker notes for about four minutes. The title slide identifies Cooper Holley and ECEN 4293. Access to the editable deck depends on its sharing settings.

The PowerPoint, PDF, and talk track in `presentation/` are earlier versions, not the redesigned deck. Download the current deck as PowerPoint from its presentation menu before replacing `presentation/Basketball_Shot_Selection.pptx` for submission.

## Attribution and assistance

The shot data comes from [DanB's NBA shot logs](https://www.kaggle.com/dansbecker/nba-shot-logs). AI assistance was used to draft the Python implementation, tests, README, and presentation. The student should review, run, and explain the work and disclose the assistance according to the course policy. No other human collaborators are claimed.

Implementation references: [scikit-learn logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [scikit-learn Brier score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html), [SciPy interp1d](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html), [pandas read_csv](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html), [Matplotlib bar](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.bar.html). The implementation is original code written for this project.
