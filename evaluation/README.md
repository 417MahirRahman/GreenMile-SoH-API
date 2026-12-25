# SoH model evaluation

The code and results behind the model comparison in the report (Sections 3.7 to 3.11, 5.2 to 5.6 and Appendix E).

| File | What it is |
|---|---|
| `GreenMile_SoH_Evaluation.ipynb` | Start here. Shows how each feature is calculated, re-runs Ridge and prints the report tables. Outputs are saved, so it can be read on GitHub without running it. |
| `greenmile_evaluation.py` | All the code: data loading, the five models, folds, training, tables and model export. |
| `results/runs.csv` | Every run: 49 Ridge and 980 neural (five models, seven feature sets, seven folds, five seeds). |

## Data

Download `B0005.mat`, `B0006.mat`, `B0007.mat` and `B0018.mat` from the NASA battery ageing dataset
(NASA Prognostics Center of Excellence data repository) into one folder. They are not stored here.

## Run

```bash
pip install -r requirements.txt
python greenmile_evaluation.py tables                                    # report tables, no data needed
python greenmile_evaluation.py check  --data path/to/mat                 # re-run Ridge and compare (seconds)
python greenmile_evaluation.py wear   --data path/to/mat                 # Ridge error on worn cycles (seconds)
python greenmile_evaluation.py export --data path/to/mat --out model.json  # rebuild ../model/greenmile_ridge_soh.json
python greenmile_evaluation.py run    --data path/to/mat --out runs.csv  # all 1,029 runs on CPU (slow)
```

To run the notebook, set `DATA` in its first cell to that folder.

## Read this first

- Only discharging samples (current below -0.1 A) are used. An earlier version also averaged the rest after
  each discharge, so its numbers (for example RMSE 0.014 on B0018) are not comparable.
- Feature sets with discharge duration are shown for information only. At a constant 2 A, duration is the SoH label.
- B0018 was not used to choose the model in this comparison, but earlier versions of the project had already
  reported results on it. The main result is therefore the four-battery rotation
  (Table 5.4): RMSE 0.045 ± 0.025, from 0.028 on B0005 to 0.082 on B0006.
- Neural results can differ slightly on another machine or library version. The versions used are in `requirements.txt`.
