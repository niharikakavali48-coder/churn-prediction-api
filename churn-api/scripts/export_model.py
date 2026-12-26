"""Split the notebook's champion_model.joblib into portable serving files.

Usage: python scripts/export_model.py path/to/champion_model.joblib
"""
import json
import sys
from pathlib import Path

import joblib

out = Path(__file__).parent.parent / "model"
bundle = joblib.load(sys.argv[1])  # load only trusted files
pipeline = bundle["pipeline"]
joblib.dump(pipeline.named_steps["prep"], out / "preprocessor.joblib")
pipeline.named_steps["model"].save_model(out / "xgb_model.json")  # portable across operating systems
(out / "metadata.json").write_text(json.dumps(
    {"model_name": bundle["model_name"], "threshold": bundle["threshold"]}, indent=2))
