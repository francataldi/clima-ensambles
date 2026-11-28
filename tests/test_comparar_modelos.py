import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from clima.comparar_modelos import comparison_table, load_results, save_models

ROOT = Path(__file__).resolve().parents[1]


def fake_metrics(scale: float, leads=(0, 24, 72, 120, 240), with_intervals=True) -> dict:
    channels = ["z500", "t2m", "q500"]
    base = np.outer(np.asarray(leads) / 24.0 + 0.1, [100.0, 1.0, 1e-4]) * scale
    r = {"inits": 10, "ensemble": {"members": 4}, "channels": channels, "lead_hours": list(leads)}
    r["mean_rmse"] = base.tolist()
    r["crps"] = (0.5 * base).tolist()
    r["spread_skill"] = np.full_like(base, 0.9).tolist()
    if with_intervals:
        r["intervals"] = {k: {"lo": (np.asarray(r[k]) * 0.9).tolist(), "hi": (np.asarray(r[k]) * 1.1).tolist()} for k in ("mean_rmse", "crps", "spread_skill")}
    return r


def test_table_has_bands_and_skips_missing_leads():
    results = {"AFNO": fake_metrics(1.0), "SFNO": fake_metrics(0.8, leads=(0, 24, 72, 120), with_intervals=False)}
    rows = comparison_table(results, ("z500", "t2m", "u10"))
    assert {r["dias"] for r in rows} == {1, 3, 5}
    assert {r["variable"] for r in rows} == {"z500", "t2m"}
    afno = next(r for r in rows if r["modelo"] == "AFNO" and r["variable"] == "z500" and r["dias"] == 5)
    assert float(afno["mean_rmse"]) == pytest.approx(510.0)
    assert float(afno["mean_rmse_lo"]) == pytest.approx(459.0) and float(afno["mean_rmse_hi"]) == pytest.approx(561.0)
    sfno = next(r for r in rows if r["modelo"] == "SFNO" and r["variable"] == "z500" and r["dias"] == 5)
    assert sfno["mean_rmse_lo"] == ""


def test_load_needs_one_label_per_file(tmp_path):
    path = tmp_path / "a" / "metrics.json"
    path.parent.mkdir()
    path.write_text(json.dumps(fake_metrics(1.0)), encoding="utf-8")
    assert list(load_results([path])) == ["a"]
    with pytest.raises(ValueError):
        load_results([path], ["uno", "dos"])


def test_files_and_script(tmp_path):
    paths = []
    for name, scale in (("afno", 1.0), ("sfno", 0.9)):
        p = tmp_path / name / "metrics.json"
        p.parent.mkdir()
        p.write_text(json.dumps(fake_metrics(scale)), encoding="utf-8")
        paths.append(str(p))
    out = save_models(load_results(paths, ["AFNO", "SFNO"]), tmp_path / "modelos")
    assert (out / "modelos.png").stat().st_size > 10_000
    with open(out / "modelos.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2 * 2 * 4
    cmd = [sys.executable, str(ROOT / "scripts" / "comparar_modelos.py"), "--metrics", *paths, "--labels", "AFNO", "SFNO", "--out", str(tmp_path / "cli")]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert "AFNO" in proc.stdout and (tmp_path / "cli" / "modelos.png").exists()
