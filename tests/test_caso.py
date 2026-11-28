import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from clima.caso import anomalias, elegir_pico, en_punto, estudiar_caso, fecha_legible, graficar_caso, guardar_caso, resumen_escenarios, titular, umbral_del_pico
from clima.data.convert import convert
from clima.data.stats import compute_stats
from clima.data.store import Era5Store
from clima.data.synthetic import make_synthetic
from clima.ensemble import EnsembleConfig
from clima.events import EVENTS, load_thresholds
from clima.forecast import BUENOS_AIRES, KELVIN, forecast
from clima.models.afno import AFNOConfig
from clima.models.forecaster import Forecaster, save_forecaster

ROOT = Path(__file__).resolve().parents[1]
DISPOSITIVO = torch.device("cpu")
PICO = "2018-02-10T18"


def make_model(store, seed=0):
    torch.manual_seed(seed)
    model = Forecaster.from_store(store, AFNOConfig(dim=16, depth=1, num_blocks=2, patch=2, noise_channels=2)).eval()
    with torch.no_grad():
        for p in model.net.head.parameters():
            p.normal_(0, 0.05)
    return model


@pytest.fixture(scope="module")
def con_ola(tmp_path_factory):
    root = tmp_path_factory.mktemp("ola")
    ds = make_synthetic("2018-01-01", "2018-02-28T18", seed=3)
    temp = ds["2m_temperature"].values
    it = int(np.flatnonzero(ds.time.values == np.datetime64(PICO))[0])
    lon, lat = ds.longitude.values, ds.latitude.values
    temp[it][np.ix_((lon > 296) & (lon < 306), (lat > -38) & (lat < -30))] += 15.0
    convert(ds, root, 2018, 2018, verbose=False)
    s = Era5Store(root)
    compute_stats(s, "2018-01-01", "2018-02-28T18", verbose=False)
    return s


def caso_armado(chances, umbral="p90", umbral_c=33.4, observado=36.1, dias=7):
    filas = [
        {"dias": k, "inicio": f"2020-01-{25 - k:02d}T18", "chance": p, "media_c": 30.0 + 0.8 * (6 - k), "p10_c": 26.0 + (6 - k), "p90_c": 34.0 + 0.5 * (6 - k), "control_c": 31.0}
        for k, p in chances.items()
    ]
    salteadas = [{"dias": k, "inicio": f"2020-01-{25 - k:02d}T18"} for k in range(1, dias + 1) if k not in chances]
    return {
        "punto": list(BUENOS_AIRES),
        "pico": "2020-01-25T18",
        "observado_c": observado,
        "anomalia_c": 7.5,
        "umbral": umbral,
        "umbral_c": umbral_c,
        "dias": dias,
        "miembros": 50,
        "ic_scale": 0.5,
        "semilla": 0,
        "anticipaciones": sorted(filas, key=lambda f: -f["dias"]),
        "salteadas": salteadas,
    }


def test_elige_el_pico_de_mayor_anomalia(con_ola):
    t = elegir_pico(con_ola, "2018-01-01", "2018-02-28T18")
    assert str(con_ola.times[t])[:13] == PICO
    idx = con_ola.time_range("2018-01-01", "2018-02-28T18")
    anom = anomalias(con_ola, idx)
    c = con_ola.index("t2m")
    a_mano = en_punto(con_ola, np.asarray(con_ola.fields[t, c])) - en_punto(con_ola, con_ola.climatology_at(t)[c])
    assert anom.max() == pytest.approx(a_mano) and a_mano > 8.0
    enero = elegir_pico(con_ola, "2018-01-01", "2018-01-31T18")
    assert str(con_ola.times[enero])[:7] == "2018-01"
    assert enero == idx[np.argmax(anom[: len(con_ola.time_range("2018-01-01", "2018-01-31T18"))])]


def test_pico_explicito_y_errores(con_ola):
    t = elegir_pico(con_ola, "2018-01-01", "2018-02-28T18", pico="2018-01-15T06")
    assert str(con_ola.times[t])[:13] == "2018-01-15T06"
    with pytest.raises(ValueError, match="no esta en los datos"):
        elegir_pico(con_ola, "2018-01-01", "2018-02-28T18", pico="2017-06-01T00")
    with pytest.raises(ValueError, match="no hay datos"):
        elegir_pico(con_ola, "2019-01-01", "2019-01-31T18")


def test_umbral_p90_del_mes_y_la_hora_o_fijo(con_ola):
    t = elegir_pico(con_ola, "2018-01-01", "2018-02-28T18")
    mes, hora = con_ola.clim_index(t)
    campo = load_thresholds(con_ola, [EVENTS["t2m_p90"]], verbose=False)["t2m_q90"][mes, hora]
    assert (mes, hora) == (1, 3)
    assert umbral_del_pico(con_ola, t, verbose=False) == pytest.approx(float(en_punto(con_ola, campo)) - KELVIN)
    assert umbral_del_pico(con_ola, t, umbral_c=35.0) == 35.0


def test_fraccion_sobre_umbral_cuenta_a_mano():
    r = resumen_escenarios(np.array([20.0, 25.0, 30.0, 35.0, 40.0]), 30.0)
    assert r == {"chance": 0.4, "media_c": 30.0, "p10_c": 22.0, "p90_c": 38.0, "control_c": 20.0}
    assert resumen_escenarios(np.array([31.0, 29.0, 33.0]), 28.0)["chance"] == 1.0


def test_caso_coincide_con_el_pronostico_directo(store):
    model = make_model(store)
    ens = EnsembleConfig(members=6, batch=3)
    c = store.index("t2m")
    comun = {"dias": 2, "pico": "2018-03-12T18", "seed": 5, "verbose": False}
    caso = estudiar_caso([model], store, "2018-03-01", "2018-03-25", ens, DISPOSITIVO, **comun)
    assert caso["pico"] == "2018-03-12T18" and caso["umbral"] == "p90" and caso["salteadas"] == []
    assert [f["dias"] for f in caso["anticipaciones"]] == [2, 1]
    assert [f["inicio"] for f in caso["anticipaciones"]] == ["2018-03-10T18", "2018-03-11T18"]
    assert caso["observado_c"] == pytest.approx(float(en_punto(store, np.asarray(store.fields[store.time_range("2018-03-12T18", "2018-03-12T18")[0], c]))) - KELVIN, abs=0.006)
    umbral = umbral_del_pico(store, store.time_range("2018-03-12T18", "2018-03-12T18")[0], verbose=False)
    for fila in caso["anticipaciones"]:
        k = fila["dias"]
        _, phys = forecast([model], store, fila["inicio"], 4 * k, ens, DISPOSITIVO, 5 + k)
        valores = en_punto(store, phys[:, 4 * k, c]) - KELVIN
        assert fila["chance"] == pytest.approx(np.mean(valores > umbral), abs=1e-3)
        assert fila["control_c"] == pytest.approx(valores[0], abs=0.006)
        assert fila["media_c"] == pytest.approx(valores.mean(), abs=0.006)
        assert fila["p10_c"] <= fila["media_c"] <= fila["p90_c"]
    mediana = float(np.median(valores))
    fijo = estudiar_caso([model], store, "2018-03-01", "2018-03-25", ens, DISPOSITIVO, umbral_c=mediana, **comun)
    assert fijo["umbral"] == "fijo" and fijo["anticipaciones"][-1]["chance"] == 0.5
    assert estudiar_caso([model], store, "2018-03-01", "2018-03-25", ens, DISPOSITIVO, **comun) == caso


def test_anticipaciones_fuera_de_los_datos(store, capsys):
    model = make_model(store)
    ens = EnsembleConfig(members=3, batch=3)
    caso = estudiar_caso([model], store, "2018-01-01", "2018-01-31", ens, DISPOSITIVO, dias=4, pico="2018-01-03T06", umbral_c=10.0)
    salida = capsys.readouterr().out
    assert [f["dias"] for f in caso["anticipaciones"]] == [2, 1]
    assert caso["salteadas"] == [{"dias": 4, "inicio": "2017-12-30T06"}, {"dias": 3, "inicio": "2017-12-31T06"}]
    assert "4 dias antes: el arranque 2017-12-30T06 esta fuera de los datos, se saltea" in salida
    assert "2 dias antes (arranque 2018-01-01T06)" in salida and "1 dia antes (arranque 2018-01-02T06)" in salida
    with pytest.raises(ValueError, match="ninguna anticipacion"):
        estudiar_caso([model], store, "2018-01-01", "2018-01-31", ens, DISPOSITIVO, dias=2, pico="2018-01-01T12", umbral_c=10.0, verbose=False)


def test_titular_resume_el_caso():
    escalera = {6: 0.1, 5: 0.2, 4: 0.62, 3: 0.7, 2: 0.86, 1: 0.96}
    assert titular(caso_armado(escalera)) == "A 4 días ya daba 62% de chance de calor fuera de lo común"
    assert titular(caso_armado(escalera, umbral="fijo", umbral_c=35.0)) == "A 4 días ya daba 62% de chance de pasar 35 °C"
    assert titular(caso_armado({3: 0.6, 2: 0.3, 1: 0.55})) == "Recién 1 día antes dio 55% de chance de calor fuera de lo común"
    assert titular(caso_armado({3: 0.2, 2: 0.4, 1: 0.3})) == "No lo vio venir con claridad: la chance de calor fuera de lo común nunca pasó de 40%"
    assert titular(caso_armado(escalera, observado=31.0)) == "Al final no hubo calor fuera de lo común: el pronóstico daba como mucho 96% de chance"
    assert titular(caso_armado({2: 0.0, 1: 0.0})) == "No lo vio venir: ningún pronóstico le daba chance de calor fuera de lo común"
    assert fecha_legible("2020-01-25T18", hora_argentina=True) == "25 de enero de 2020 a las 15 h (hora argentina)"
    assert fecha_legible("2020-01-01T00", hora_argentina=True) == "31 de diciembre de 2019 a las 21 h (hora argentina)"
    assert fecha_legible("2020-01-01T00") == "1 de enero de 2020 a las 0 h (hora UTC)"


def test_figura_y_json(tmp_path):
    caso = caso_armado({6: 0.1, 5: 0.2, 4: 0.62, 3: 0.7, 2: 0.86, 1: 0.96})
    path = graficar_caso(caso, tmp_path / "p90")
    assert path.name == "caso_ola_de_calor.png" and path.stat().st_size > 10_000
    fijo = caso_armado({2: 0.3, 1: 0.8}, umbral="fijo", umbral_c=35.0, observado=35.2, dias=3)
    assert graficar_caso(fijo, tmp_path / "fijo").stat().st_size > 10_000
    assert json.loads(guardar_caso(caso, tmp_path).read_text()) == caso


def test_script_de_punta_a_punta(store, tmp_path):
    ckpt = tmp_path / "modelo.pt"
    save_forecaster(ckpt, make_model(store))
    out = tmp_path / "caso"
    cmd = [sys.executable, str(ROOT / "scripts" / "caso_ola_de_calor.py"), "--checkpoints", str(ckpt), "--data", str(store.root), "--start", "2018-03-01", "--end", "2018-03-20"]
    cmd += ["--days", "2", "--members", "4", "--batch", "2", "--device", "cpu", "--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr
    caso = json.loads((out / "caso.json").read_text())
    assert (out / "caso_ola_de_calor.png").stat().st_size > 10_000
    assert caso["punto"] == list(BUENOS_AIRES) and caso["miembros"] == 4 and caso["umbral"] == "p90"
    assert [f["dias"] for f in caso["anticipaciones"]] == [2, 1]
    assert "2 dias antes (arranque" in proc.stdout and "1 dia antes (arranque" in proc.stdout
