from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

VARIABLES = ("z500", "t850", "t2m", "u10")
DIAS = (1, 3, 5, 7, 10)
FIGURAS = {
    "evaluacion": ("skill.png", "horizonte.png", "scorecard.png", "confiabilidad.png", "roc.png", "rank_histograms.png"),
    "comparacion": ("estrategias.png",),
    "calibracion": ("calibracion.png",),
    "caso": ("caso_ola_de_calor.png",),
    "pronostico": ("buenos_aires_t2m.png", "t2m_ensamble.gif"),
}


def numero(x: float | None, cifras: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    if x == 0:
        return "0"
    decimales = max(0, cifras - 1 - int(np.floor(np.log10(abs(x)))))
    return f"{x:.{decimales}f}".replace(".", ",")


def con_intervalo(valor: float, lo: float | None, hi: float | None, cifras: int = 3) -> str:
    if lo is None or hi is None:
        return numero(valor, cifras)
    return f"{numero(valor, cifras)} ({numero(lo, cifras)} a {numero(hi, cifras)})"


def _leer(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _valor(m: dict, key: str, i: int, c: int) -> tuple[float, float | None, float | None]:
    v = float(np.asarray(m[key], dtype=np.float64)[i, c])
    band = m.get("intervals", {}).get(key)
    if not band:
        return v, None, None
    return v, float(np.asarray(band["lo"], dtype=np.float64)[i, c]), float(np.asarray(band["hi"], dtype=np.float64)[i, c])


def _tabla(encabezado: list[str], filas: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(encabezado) + " |", "|" + "---|" * len(encabezado), *("| " + " | ".join(f) + " |" for f in filas)]


def seccion_evaluacion(m: dict) -> list[str]:
    names = m["channels"]
    leads = m["lead_hours"]
    dias = [d for d in DIAS if d * 24 in leads]
    out = [f"## Evaluación ({m['inits']} inicializaciones, {m['ensemble']['members']} miembros, escala {numero(m['ensemble'].get('ic_scale'), 2)})", ""]
    filas = []
    for var in (v for v in VARIABLES if v in names):
        c = names.index(var)
        for d in dias:
            i = leads.index(d * 24)
            fila = [var, str(d)]
            for key in ("mean_rmse", "det_rmse"):
                fila.append(con_intervalo(*_valor(m, key, i, c)))
            for key in ("persist_rmse", "clim_rmse"):
                fila.append(numero(_valor(m, key, i, c)[0]))
            for key in ("mean_gain_pct", "spread_skill"):
                if key in m:
                    fila.append(con_intervalo(*_valor(m, key, i, c), cifras=2))
                else:
                    fila.append("–")
            filas.append(fila)
    out += _tabla(["variable", "días", "RMSE media", "RMSE control", "persistencia", "climatología", "mejora de la media (%)", "dispersión/error"], filas)
    if "det_rmse_por_inicio" in m:
        out += ["", "Convención de WeatherBench 1 (promedio de las raíces por inicialización):", ""]
        filas = []
        for var in (v for v in VARIABLES if v in names):
            c = names.index(var)
            for d in dias:
                i = leads.index(d * 24)
                filas.append([var, str(d), numero(_valor(m, "mean_rmse_por_inicio", i, c)[0]), numero(_valor(m, "det_rmse_por_inicio", i, c)[0])])
        out += _tabla(["variable", "días", "RMSE media", "RMSE control"], filas)
    if "horizon_days" in m:
        h = m["horizon_days"]
        band = m.get("intervals", {}).get("horizon_days", {})
        out += ["", f"Horizonte útil (ACC sobre {numero(h['threshold'], 2)}), en días:", ""]
        filas = []
        for var in (v for v in VARIABLES if v in names):
            c = names.index(var)
            fila = [var]
            for key in ("det_acc", "mean_acc"):
                lo = band.get(key, {}).get("lo", [None] * len(names))[c]
                hi = band.get(key, {}).get("hi", [None] * len(names))[c]
                fila.append(con_intervalo(h[key][c], lo, hi, cifras=2))
            filas.append(fila)
        out += _tabla(["variable", "control", "media"], filas)
    return out


def seccion_eventos(m: dict) -> list[str]:
    leads = m["lead_hours"]
    dias = [d for d in DIAS if d * 24 in leads]
    out = ["## Eventos sobre el percentil 90", ""]
    filas = []
    for nombre, ev in m.get("events", {}).items():
        for region in ("global", "sudamerica"):
            r = ev["regions"].get(region)
            if r is None:
                continue
            for d in dias:
                i = leads.index(d * 24)
                filas.append([nombre, region, str(d), numero(r["auc"][i], 2), numero(r["bss"][i], 2), numero(r["base_rate"][i], 2)])
    return out + _tabla(["evento", "región", "días", "área ROC", "Brier skill score", "frecuencia observada"], filas)


def seccion_estrategias(comp: dict, titulo: str, variable: str = "z500") -> list[str]:
    out = [f"## {titulo}", ""]
    if comp.get("mejor_escala") is not None:
        out += [f"Mejor escala de la perturbación inicial: **{numero(comp['mejor_escala'], 2)}**", ""]
    filas = []
    for name, r in comp["strategies"].items():
        if variable not in r["channels"]:
            continue
        c = r["channels"].index(variable)
        for d in (1, 3, 5):
            if d * 24 not in r["lead_hours"]:
                continue
            i = r["lead_hours"].index(d * 24)
            crps = float(np.asarray(r["crps"])[i, c])
            band = r.get("intervals", {}).get("crpss")
            ref = comp["strategies"].get(comp.get("reference"))
            skill = None if ref is None else 1.0 - crps / max(float(np.asarray(ref["crps"])[i, c]), 1e-12)
            lo = None if not band else float(np.asarray(band["lo"])[i, c])
            hi = None if not band else float(np.asarray(band["hi"])[i, c])
            filas.append(
                [
                    comp.get("labels", {}).get(name, name),
                    str(d),
                    numero(crps),
                    "–" if skill is None else con_intervalo(100 * skill, None if lo is None else 100 * lo, None if hi is None else 100 * hi, 2),
                    numero(float(np.asarray(r["spread_skill"])[i, c]), 2),
                ]
            )
    return out + _tabla([f"estrategia ({variable})", "días", "CRPS", "mejora frente a la referencia (%)", "dispersión/error"], filas)


def seccion_caso(caso: dict) -> list[str]:
    out = ["## Caso de estudio", "", f"Pico {caso['pico']} UTC: {numero(caso['observado_c'])} °C, umbral {numero(caso['umbral_c'])} °C ({caso['umbral']})", ""]
    filas = [[str(a["dias"]), f"{round(100 * a['chance'])}%", numero(a["media_c"]), f"{numero(a['p10_c'])} a {numero(a['p90_c'])}"] for a in caso["anticipaciones"]]
    return out + _tabla(["días antes", "chance", "media (°C)", "rango 10–90 (°C)"], filas)


def resumir(runs: str | Path) -> str:
    runs = Path(runs)
    partes = []
    m = _leer(runs / "evaluacion" / "metrics.json")
    if m:
        partes += [seccion_evaluacion(m), seccion_eventos(m)]
    cal = _leer(runs / "calibracion" / "comparacion.json")
    if cal:
        partes.append(seccion_estrategias(cal, "Calibración de la perturbación inicial (2019)"))
    comp = _leer(runs / "comparacion" / "comparacion.json")
    if comp:
        partes.append(seccion_estrategias(comp, "Estrategias de ensamble (2020)"))
    caso = _leer(runs / "caso" / "caso.json")
    if caso:
        partes.append(seccion_caso(caso))
    if not partes:
        raise FileNotFoundError(f"no hay resultados en {runs}")
    return "\n\n".join("\n".join(p) for p in partes) + "\n"


def copiar_publicables(runs: str | Path, docs: str | Path) -> list[Path]:
    runs, docs = Path(runs), Path(docs)
    copiados = []
    (docs / "img").mkdir(parents=True, exist_ok=True)
    for carpeta, nombres in FIGURAS.items():
        for nombre in nombres:
            origen = runs / carpeta / nombre
            if origen.exists():
                copiados.append(Path(shutil.copy2(origen, docs / "img" / nombre)))
    web = runs / "visor" / "web"
    if (web / "index.html").exists() and (web / "visor.bin").exists():
        for nombre in ("visor.bin", "index.html"):
            copiados.append(Path(shutil.copy2(web / nombre, docs / nombre)))
    return copiados
