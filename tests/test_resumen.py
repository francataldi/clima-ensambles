import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from clima.compare import save_comparison, sweep_ic_scale
from clima.ensemble import EnsembleConfig
from clima.evaluate import evaluate, save_report
from clima.models.afno import AFNOConfig
from clima.models.forecaster import Forecaster
from clima.resumen import con_intervalo, copiar_publicables, numero, resumir

ROOT = Path(__file__).resolve().parents[1]


def test_numbers_use_comma_and_significant_digits():
    assert numero(82.64) == "82,6"
    assert numero(577.3) == "577"
    assert numero(0.7364) == "0,736"
    assert numero(1021.0) == "1021"
    assert numero(None) == "–" and numero(float("nan")) == "–" and numero(0.0) == "0"
    assert con_intervalo(0.95, 0.91, 0.99, 2) == "0,95 (0,91 a 0,99)"
    assert con_intervalo(0.95, None, None, 2) == "0,95"


def make_model(store):
    torch.manual_seed(0)
    model = Forecaster.from_store(store, AFNOConfig(dim=16, depth=1, num_blocks=2, patch=2, noise_channels=2)).eval()
    with torch.no_grad():
        for p in model.net.head.parameters():
            p.normal_(0, 0.05)
    return model


def make_runs(store, root: Path) -> Path:
    model = make_model(store)
    ens = EnsembleConfig(members=4, batch=4)
    result = evaluate([model], store, "2018-03-01", "2018-03-25", steps=4, every=8, ens=ens, verbose=False, bootstrap=50, event_metrics=False)
    save_report(result, root / "evaluacion")
    base = EnsembleConfig(members=4, batch=4, ic_scale=0.5, model_noise=False)
    save_comparison(sweep_ic_scale([model], store, "2018-03-01", "2018-03-25", (0.2, 0.5), base, steps=4, every=8, verbose=False), root / "calibracion")
    caso = {"pico": "2018-03-20T18", "observado_c": 31.2, "umbral_c": 29.0, "umbral": "p90", "anticipaciones": [{"dias": 2, "chance": 0.4, "media_c": 28.1, "p10_c": 26.0, "p90_c": 30.5}]}
    (root / "caso").mkdir()
    (root / "caso" / "caso.json").write_text(json.dumps(caso), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def runs(store, tmp_path_factory):
    return make_runs(store, tmp_path_factory.mktemp("resumen") / "runs")


def test_summary_covers_every_section(runs):
    text = resumir(runs)
    for heading in ("## Evaluación", "## Calibración", "## Caso de estudio", "Horizonte útil", "WeatherBench 1"):
        assert heading in text
    assert "Mejor escala de la perturbación inicial" in text
    m = json.loads((runs / "evaluacion" / "metrics.json").read_text(encoding="utf-8"))
    c = m["channels"].index("z500")
    i = m["lead_hours"].index(24)
    row = next(line for line in text.splitlines() if line.startswith("| z500 | 1 |"))
    assert numero(np.asarray(m["mean_rmse"])[i, c]) in row and " a " in row
    assert "| 2 | 40% |" in text


def test_copy_and_script(runs, tmp_path):
    (runs / "visor" / "web").mkdir(parents=True, exist_ok=True)
    (runs / "visor" / "web" / "index.html").write_text("<html></html>", encoding="utf-8")
    (runs / "visor" / "web" / "visor.bin").write_bytes(b"\x1f\x8b")
    for name in ("caso/caso_ola_de_calor.png", "evaluacion/skill.png", "evaluacion/horizonte.png"):
        (runs / name).write_bytes(b"png")
    docs = tmp_path / "docs"
    names = {p.name for p in copiar_publicables(runs, docs)}
    assert {"index.html", "visor.bin", "caso_ola_de_calor.png", "skill.png", "horizonte.png"} <= names
    assert (docs / "img" / "horizonte.png").exists() and (docs / "visor.bin").read_bytes() == b"\x1f\x8b"
    out = tmp_path / "resumen.md"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "resumen_resultados.py"), "--runs", str(runs), "--out", str(out)], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "## Evaluación" in out.read_text(encoding="utf-8")
