"""End-to-end check: the pipeline trains and writes a valid submission."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic_data import make  # noqa: E402


def test_pipeline_writes_valid_submission(tmp_path):
    make(tmp_path, users=600)
    out = tmp_path / "submission.csv"
    subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "train.py"),
         "--train", str(tmp_path / "train.csv"),
         "--evaluation", str(tmp_path / "evaluation.csv"),
         "--out", str(out), "--cache-dir", str(tmp_path / "cache"),
         "--nn", "0", "--seeds", "1", "--als-iters", "2",
         "--max-trees", "60", "--min-leaf", "20", "--threads", "2"],
        check=True,
    )
    result = pd.read_csv(out)
    expected = pd.read_csv(tmp_path / "evaluation.csv", usecols=["rowid"])
    assert set(result["rowid"]) == set(expected["rowid"])
    assert result["predicted_probability"].between(0, 1).all()
