# Environment & Nutrition — research workspace (C4)

Training code, experiment data and the research dashboard for the
**Environmental Quality & Context-Aware Nutrition / Hydration Timing**
component. Moved here out of
[`environment-nutrition-service`](https://github.com/fullsterkur-ai/environment-nutrition-service)
so that repository keeps only the runtime service (request → load model →
predict → response).

## Layout

| Path | What it is |
|---|---|
| `ml/` | Dataset preparation, feature engineering, training and evaluation scripts |
| `data/` | Synthetic development dataset (5 000 sessions) |
| `artifacts/` | Experiment outputs: metrics, reports, figures, split manifests |
| `dashboard/` | Streamlit dashboard used for the research demo |
| `research/` | Pure analysis helpers (research-export completeness summary) |
| `tests/` | Tests for the training/evaluation code and the dashboard artifacts |

## Running

```bash
pip install -r requirements.txt
python -m ml.pp1_optimize          # re-train, writes into artifacts/
pytest                             # training/evaluation tests
streamlit run dashboard/app.py     # research dashboard
```

Model binaries (`*.joblib`) and participant-level out-of-fold prediction files
are **not** committed — regenerate them locally with the scripts above.

The dashboard imports the live service code for timing rules and for its
in-process TEQS / timing / weather fall-backs. Check the service repository out
next to this one, or point `ENS_SERVICE_PATH` at it:

```bash
ENS_SERVICE_PATH=/path/to/environment-nutrition-service streamlit run dashboard/app.py
```

## Notes

- Accuracy figures in `artifacts/` come from open datasets (PMData, open
  strength-training sets) and synthetic data — they are feasibility estimates,
  not results from this project's own participants.
- Real participant data collection starts separately; nothing in this folder
  contains identifiable data.
