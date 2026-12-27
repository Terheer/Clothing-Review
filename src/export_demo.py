"""Write the baseline model as a JavaScript file, so the demo page can run it in the browser."""
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
saved = joblib.load(ROOT / "models" / "baseline_logreg.joblib")
tfidf, logreg = saved["model"][0], saved["model"][1]

# One line per term: term, how rare it is (idf), and its weight (positive pushes towards unhappy)
terms = "\n".join(f"{t}\t{i:.4f}\t{w:.4f}" for t, i, w in zip(tfidf.get_feature_names_out(), tfidf.idf_, logreg.coef_[0]))

# What each cut-off means on the 4,527 test reviews: cut-off, % of unhappy found, % of flags right, % flagged
test = pd.read_csv(ROOT / "data" / "baseline_test_predictions.csv")
trade = []
for cut in range(5, 96):
    flagged = test["score"] >= cut / 100
    trade.append([cut, round(100 * flagged[test["unhappy"] == 1].mean(), 1), round(100 * test.loc[flagged, "unhappy"].mean(), 1), round(100 * flagged.mean(), 1)])

(ROOT / "demo" / "model.js").write_text(
    "// Made by src/export_demo.py. Each line of terms: term, idf, weight.\n"
    f"const MODEL = {{ intercept: {logreg.intercept_[0]:.6f}, cutoff: {saved['cutoff']:.4f},\n  trade: {json.dumps(trade)},\n  terms: `{terms}` }};\n",
    encoding="utf-8")
print(f"{len(terms.splitlines()):,} terms written")
