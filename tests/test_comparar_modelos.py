import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from clima.comparar_modelos import comparison_table, gains_table, load_results, load_side_files, paired_gains, save_models
from clima.ensemble import EnsembleConfig
from clima.evaluate import evaluate, save_report
from clima.models.afno import AFNOConfig
from clima.models.forecaster import Forecaster
from clima.models.sfno import SFNOConfig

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


def evaluated(store, cfg, root: Path, name: str, start: str = "2018-03-01") -> str:
    torch.manual_seed(0)
    model = Forecaster.from_store(store, cfg).eval()
    with torch.no_grad():
        model.net.head.weight.normal_(0, 0.05)
    result = evaluate([model], store, start, "2018-03-25", steps=4, every=4, ens=EnsembleConfig(members=4, batch=4), verbose=False, event_metrics=False, bootstrap=100)
    save_report(result, root / name)
    return str(root / name / "metrics.json")


@pytest.fixture(scope="module")
def evaluaciones(store, tmp_path_factory):
    root = tmp_path_factory.mktemp("modelos")
    afno = evaluated(store, AFNOConfig(dim=16, depth=1, num_blocks=2, patch=2, noise_channels=2), root, "afno")
    sfno = evaluated(store, SFNOConfig(dim=16, depth=1, num_blocks=2, patch=2, noise_channels=2), root, "sfno")
    corrida = evaluated(store, AFNOConfig(dim=16, depth=1, num_blocks=2, patch=2, noise_channels=2), root, "corrida", start="2018-03-03")
    return root, afno, sfno, corrida


def test_paired_gains_are_zero_against_itself_and_need_same_dates(evaluaciones):
    _, afno, sfno, corrida = evaluaciones
    paths = [afno, afno, sfno, corrida]
    labels = ["AFNO", "AFNO otra vez", "SFNO", "otras fechas"]
    results = load_results(paths, labels)
    per_init = load_side_files(paths, labels, "por_inicio.npz")
    gains = paired_gains(results, per_init)
    assert gains["referencia"] == "AFNO" and gains["omitidos"] == {"otras fechas": "no son las mismas fechas"}
    same = gains["modelos"]["AFNO otra vez"]
    assert set(same) == {"mejora_rmse", "mejora_crps", "mejora_rmse_polos"}
    for band in same.values():
        assert np.allclose(band["valor"][1:], 0.0) and np.allclose(band["lo"][1:], 0.0) and np.allclose(band["hi"][1:], 0.0)
    other = gains["modelos"]["SFNO"]["mejora_crps"]
    assert np.all(other["lo"][1:] <= other["valor"][1:] + 1e-9) and np.all(other["valor"][1:] <= other["hi"][1:] + 1e-9)
    rows = gains_table(results, gains, ("z500", "t2m"))
    assert {r["modelo"] for r in rows} == {"AFNO otra vez", "SFNO"} and {r["dias"] for r in rows} == {1}
    assert float(rows[0]["mejora_crps_lo"]) <= float(rows[0]["mejora_crps"]) <= float(rows[0]["mejora_crps_hi"])


def test_script_compares_architectures_with_pairs_and_latitudes(evaluaciones):
    root, afno, sfno, _ = evaluaciones
    out = root / "arquitecturas"
    cmd = [sys.executable, str(ROOT / "scripts" / "comparar_modelos.py"), "--metrics", afno, sfno, "--labels", "AFNO", "SFNO", "--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    for name in ("modelos.png", "modelos.csv", "mejoras.png", "mejoras.csv", "latitudes.png"):
        assert (out / name).stat().st_size > 100, name
    with open(out / "mejoras.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and {"mejora_rmse_polos", "mejora_crps_lo"} <= set(rows[0])
