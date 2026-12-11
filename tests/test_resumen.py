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
from clima.resumen import bloques_readme, con_intervalo, copiar_publicables, corto, filas_tecnico, numero, resumir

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


def test_paste_blocks_work_with_a_short_evaluation(runs):
    text = resumir(runs)
    for heading in ("## Para pegar en el README", "## To paste in README.en", "## Para pegar en TECNICO"):
        assert heading in text
    m = json.loads((runs / "evaluacion" / "metrics.json").read_text(encoding="utf-8"))
    c, i = m["channels"].index("z500"), m["lead_hours"].index(24)
    media = np.asarray(m["mean_rmse"])[i, c]
    assert f"**{corto(media)}**" in bloques_readme(runs, "es")
    assert f"**{corto(media, '.')}**" in bloques_readme(runs, "en")
    assert "Escala de la perturbación inicial elegida con 2019" in filas_tecnico(runs)


def test_short_numbers_follow_the_readme_style():
    assert corto(82.64) == "83" and corto(1021.4) == "1021"
    assert corto(0.744) == "0,74" and corto(0.744, ".") == "0.74"
    assert corto(12.3, ratio=True) == "12,30" and corto(None) == "–"


def metricas_completas(tmp_path: Path) -> Path:
    leads = [6 * k for k in range(41)]
    names = ["z500", "t2m", "u10"]
    base = np.array([80.0, 0.7, 0.8])

    def tabla(escala: float, crece: float = 1.0) -> list:
        return [list(base * escala * (1.0 + crece * h / 24.0)) for h in leads]

    m = {
        "inits": 178,
        "range": ["2020-01-01", "2020-12-31T18"],
        "lead_hours": leads,
        "channels": names,
        "ensemble": {"members": 50, "ic_scale": 0.3},
        "mean_rmse": tabla(1.0),
        "det_rmse": tabla(1.1),
        "persist_rmse": tabla(7.0),
        "clim_rmse": tabla(10.0, 0.0),
        "mean_rmse_por_inicio": tabla(0.95),
        "det_rmse_por_inicio": tabla(1.05),
        "spread_skill": [[1.2, 0.97, 0.8]] * len(leads),
        "mean_gain_pct": [[23.0, 18.0, 22.0]] * len(leads),
        "det_acc": [[0.9, 0.9, 0.9]] * len(leads),
        "horizon_days": {"threshold": 0.6, "det_acc": [7.5, 9.0, 6.0], "mean_acc": [8.5, 10.0, 7.0]},
    }
    m["intervals"] = {
        "mean_rmse": {"lo": (np.asarray(m["mean_rmse"]) * 0.97).tolist(), "hi": (np.asarray(m["mean_rmse"]) * 1.03).tolist()},
        "spread_skill": {"lo": [[1.1, 0.93, 0.7]] * len(leads), "hi": [[1.3, 1.01, 0.9]] * len(leads)},
        "mean_gain_pct": {"lo": [[21.0, 16.0, 20.0]] * len(leads), "hi": [[25.0, 20.0, 24.0]] * len(leads)},
    }
    regiones = {r: {"auc": [0.93] * len(leads), "bss": [0.4] * len(leads), "base_rate": [0.18] * len(leads)} for r in ("global", "sudamerica")}
    m["events"] = {"t2m_p90": {"regions": regiones}}
    (tmp_path / "evaluacion").mkdir(parents=True)
    (tmp_path / "evaluacion" / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    crps = [[10.0, 0.5, 0.6]] * len(leads)
    mejor = {"lead_hours": leads, "channels": names, "crps": [[9.2, 0.45, 0.55]] * len(leads), "spread_skill": [[0.98, 0.9, 0.9]] * len(leads)}
    mejor["intervals"] = {"crpss": {"lo": [[0.06, 0.05, 0.05]] * len(leads), "hi": [[0.1, 0.12, 0.1]] * len(leads)}}
    comp = {"reference": "ci", "strategies": {"ci": {"lead_hours": leads, "channels": names, "crps": crps, "spread_skill": [[0.9, 0.8, 0.8]] * len(leads)}, "ci+ruido": mejor}}
    (tmp_path / "comparacion").mkdir()
    (tmp_path / "comparacion" / "comparacion.json").write_text(json.dumps(comp), encoding="utf-8")
    return tmp_path


def test_readme_blocks_have_every_table_with_its_interval(tmp_path):
    runs = metricas_completas(tmp_path / "runs")
    es = bloques_readme(runs, "es")
    assert "| Altura de las ondas de la atmósfera (m²/s²) | 1 día | **160** (entre 155 y 165) | 176 | 1120 | 800 |" in es
    assert "|  | 5 días | **480** (entre 466 y 494) | 528 | 3360 | 800 |" in es
    assert "se equivoca **7 veces menos**" in es
    assert "un **23% menos** que un pronóstico único (entre 21% y 25%)" in es
    assert "| 1 día | 1,20 (entre 1,10 y 1,30) | 0,97 (entre 0,93 y 1,01) | duda de más / justo: el 1 está dentro del margen |" in es
    assert "| Lo anterior **más** un ruido que la red aprendió a usar | **8% mejor** (entre 6% y 10%); cociente 0,98 |" in es
    assert "| Arrancar desde puntos apenas distintos | la referencia; cociente 0,90 |" in es
    assert "| Todo el planeta | 93 de cada 100 | 93 de cada 100 | 93 de cada 100 |" in es
    assert "pasó **18 de cada 100** en todo el planeta" in es
    filas = [line for line in es.split("### 6.")[1].splitlines() if line.startswith("| ") and "Modelo (" not in line]
    tres_dias = [float(f.split(" | ")[1].strip("*")) for f in filas]
    assert tres_dias == sorted(tres_dias, reverse=True) and len(filas) == 6
    en = bloques_readme(runs, "en")
    assert "| Temperature at 2 m (°C) | 1 day | **1.40** (between 1.36 and 1.44) |" in en
    assert "**8% better** (between 6% and 10%)" in en


def test_tecnico_rows_name_their_source(tmp_path):
    runs = metricas_completas(tmp_path / "runs")
    text = filas_tecnico(runs)
    assert "Evaluación de 178 inicializaciones, 50 miembros y escala 0,30." in text
    assert "| RMSE de z500, media del ensamble | 1 d: 160 (155 a 165);" in text
    assert "| Frecuencia observada de `t2m > p90` en el año de prueba, Sudamérica | 0,18 |" in text
    assert "Horizonte útil de z500 (ACC sobre 0,60), media, en días | 8,5 |" in text
    assert "| RMSE de z500, climatología | 800 |" in text
    assert "| Dispersión sobre RMSE de la media, t2m | 1 d: 0,970 (0,930 a 1,01);" in text
    assert all(line.count(" | ") == 2 for line in text.splitlines() if line.startswith("| ") and "---" not in line)
