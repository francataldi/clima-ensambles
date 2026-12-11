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
    pegar = [texto for texto in (bloques_readme(runs, "es"), bloques_readme(runs, "en"), filas_tecnico(runs)) if texto]
    return "\n\n".join(["\n".join(p) for p in partes] + [texto.rstrip("\n") for texto in pegar]) + "\n"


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


PUBLICADOS = (
    ("IFS T42", 489.0, 743.0),
    ("ResNet", 284.0, 499.0),
    ("IFS T63", 268.0, 463.0),
    ("IFS", 154.0, 334.0),
)

TEXTOS = {
    "es": {
        "decimal": ",",
        "entre": "entre {lo} y {hi}",
        "horas": "6 horas",
        "dia": "1 día",
        "dias": "{d} días",
        "variables": {"z500": "Altura de las ondas de la atmósfera (m²/s²)", "t2m": "Temperatura a 2 m (°C)", "u10": "Viento a 10 m (m/s)"},
        "varas": ["Qué se pronostica", "Plazo", "Promedio de los {m} futuros", "Un solo pronóstico", '"Igual que hoy"', '"Lo normal"'],
        "duda": ["Plazo", "Ondas de la atmósfera", "Temperatura", "Lectura"],
        "lecturas": ("duda de más", "duda de menos", "justo: el 1 está dentro del margen"),
        "estrategias": ["Cómo se generan los futuros", "Resultado a {d}"],
        "referencia": "la referencia",
        "mejor": "**{v}% mejor** ({rango})",
        "peor": "{v}% peor ({rango})",
        "cociente": "cociente {v}",
        "eventos": ["Dónde"],
        "a_plazo": "A {p}",
        "de_cada": "{v} de cada 100",
        "regiones": {"global": "Todo el planeta", "sudamerica": "Sudamérica"},
        "weatherbench": ["Modelo (error en las ondas de la atmósfera, m²/s²)", "3 días", "5 días"],
        "modelos": {
            "IFS T42": "Modelo físico de baja resolución (IFS T42)",
            "ResNet": "Red neuronal publicada (ResNet de Rasp y Thuerey, 2021)",
            "IFS T63": "Modelo físico de resolución media (IFS T63)",
            "IFS": "El modelo físico europeo en su versión operativa (IFS), la referencia mundial",
            "control": "**Este proyecto, un solo pronóstico**",
            "media": "**Este proyecto, promedio de {m} futuros**",
        },
        "vinetas": [
            'A 1 día, en la altura de las ondas de la atmósfera, se equivoca **{veces} veces menos** que decir "mañana va a estar igual que hoy" ({media} contra {persistencia}).',
            "A {d}, el promedio de los {m} se equivoca un **{ganancia}% menos** que un pronóstico único ({rango}).",
            "Si se toma un lugar donde hizo calor extremo y otro donde no, a 1 día el modelo le había dado más chances al correcto **{auc1} de cada 100 veces**, y a {d}, {aucd}.",
            "En {anio}, el calor que tendría que pasar 10 de cada 100 veces pasó **{global_} de cada 100** en todo el planeta y {sud} de cada 100 en Sudamérica.",
        ],
        "titulos": (
            "Para pegar en el README",
            'Viñetas de "En 30 segundos"',
            "1. Contra las dos apuestas fáciles",
            "3. Cuánto duda",
            "4. Estrategias de ensamble",
            "5. Calor fuera de lo común",
            "6. Contra WeatherBench",
        ),
    },
    "en": {
        "decimal": ".",
        "entre": "between {lo} and {hi}",
        "horas": "6 hours",
        "dia": "1 day",
        "dias": "{d} days",
        "variables": {"z500": "Height of the atmospheric waves (m²/s²)", "t2m": "Temperature at 2 m (°C)", "u10": "Wind at 10 m (m/s)"},
        "varas": ["What is forecast", "Lead time", "Average of the {m} futures", "Single forecast", "Persistence", "Climatology"],
        "duda": ["Lead time", "Atmospheric waves", "Temperature", "Reading"],
        "lecturas": ("too unsure", "too sure", "right: 1 is within the margin"),
        "estrategias": ["How the futures are made", "Result at {d}"],
        "referencia": "the reference",
        "mejor": "**{v}% better** ({rango})",
        "peor": "{v}% worse ({rango})",
        "cociente": "ratio {v}",
        "eventos": ["Where"],
        "a_plazo": "At {p}",
        "de_cada": "{v} out of 100",
        "regiones": {"global": "Whole planet", "sudamerica": "South America"},
        "weatherbench": ["Model (error in the atmospheric waves, m²/s²)", "3 days", "5 days"],
        "modelos": {
            "IFS T42": "Low-resolution physics model (IFS T42)",
            "ResNet": "Published neural network (ResNet by Rasp and Thuerey, 2021)",
            "IFS T63": "Medium-resolution physics model (IFS T63)",
            "IFS": "The operational European physics model (IFS), the world reference",
            "control": "**This project, single forecast**",
            "media": "**This project, average of {m} futures**",
        },
        "vinetas": [
            'At 1 day, for the height of the atmospheric waves, its error is **{veces} times smaller** than saying "tomorrow will be like today" ({media} vs {persistencia}).',
            "At {d}, the average of the {m} has **{ganancia}% less error** than a single forecast ({rango}).",
            "Given one place with extreme heat and one without, the model had given higher odds to the right one **{auc1} times out of 100** at 1 day, and {aucd} at {d}.",
            "In {anio}, the heat that should happen 10 times in 100 happened **{global_} times in 100** over the whole planet and {sud} in 100 over South America.",
        ],
        "titulos": ("To paste in README.en", '"In 30 seconds" bullets', "1. Against the two easy bets", "3. How unsure it is", "4. Ensemble strategies", "5. Unusual heat", "6. Against WeatherBench"),
    },
}

ESTRATEGIAS = {
    "es": {
        "ci": "Arrancar desde puntos apenas distintos",
        "ci+ruido": "Lo anterior **más** un ruido que la red aprendió a usar",
        "ruido": "Solo el ruido aprendido",
        "mc_dropout": "Apagar partes de la red al azar",
    },
    "en": {
        "ci": "Starting from slightly different points",
        "ci+ruido": "The above **plus** a noise the network learned to use",
        "ruido": "Only the learned noise",
        "mc_dropout": "Randomly switching off parts of the network",
    },
}


def corto(x: float | None, decimal: str = ",", ratio: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    texto = f"{x:.2f}" if ratio or abs(x) < 10 else f"{x:.0f}"
    return texto.replace(".", decimal)


def _plazo(t: dict, horas: int) -> str:
    if horas < 24:
        return t["horas"]
    d = horas // 24
    return t["dia"] if d == 1 else t["dias"].format(d=d)


def _con_rango(t: dict, valor: float, lo: float | None, hi: float | None, ratio: bool = False, negrita: bool = False) -> str:
    v = corto(valor, t["decimal"], ratio)
    v = f"**{v}**" if negrita else v
    if lo is None or hi is None:
        return v
    return f"{v} ({t['entre'].format(lo=corto(lo, t['decimal'], ratio), hi=corto(hi, t['decimal'], ratio))})"


def _dias(m: dict, deseados: tuple[int, ...]) -> list[int]:
    return [d for d in deseados if d * 24 in m["lead_hours"]]


def bloques_readme(runs: str | Path, idioma: str = "es") -> str:
    t = TEXTOS[idioma]
    runs = Path(runs)
    m = _leer(runs / "evaluacion" / "metrics.json")
    if m is None:
        return ""
    names, leads = m["channels"], m["lead_hours"]
    miembros = m["ensemble"]["members"]
    salida = [f"## {t['titulos'][0]}", ""]

    def valor(key: str, var: str, horas: int) -> tuple[float, float | None, float | None]:
        return _valor(m, key, leads.index(horas), names.index(var))

    if "z500" in names:
        media1 = valor("mean_rmse", "z500", 24)[0]
        pers1 = valor("persist_rmse", "z500", 24)[0]
        veces = pers1 / media1
        vinetas = [t["vinetas"][0].format(veces=f"{veces:.0f}" if veces >= 3 else corto(veces, t["decimal"]), media=corto(media1, t["decimal"]), persistencia=corto(pers1, t["decimal"]))]
        if "mean_gain_pct" in m and 120 in leads:
            g, lo, hi = valor("mean_gain_pct", "z500", 120)
            rango = "–" if lo is None else t["entre"].format(lo=f"{lo:.0f}%", hi=f"{hi:.0f}%")
            vinetas.append(t["vinetas"][1].format(d=_plazo(t, 120), m=miembros, ganancia=f"{g:.0f}", rango=rango))
        eventos = m.get("events", {}).get("t2m_p90", {}).get("regions", {})
        if "global" in eventos and "sudamerica" in eventos:
            auc = eventos["global"]["auc"]
            vinetas.append(t["vinetas"][2].format(auc1=_entero(auc[leads.index(24)]), aucd=_entero(auc[leads.index(120)]) if 120 in leads else "–", d=_plazo(t, 120)))
            vinetas.append(
                t["vinetas"][3].format(
                    anio=str(m.get("range", ["2020"])[0])[:4], global_=_entero(eventos["global"]["base_rate"][leads.index(24)]), sud=_entero(eventos["sudamerica"]["base_rate"][leads.index(24)])
                )
            )
        salida += [f"### {t['titulos'][1]}", "", *(f"- {v}" for v in vinetas), ""]
    filas = []
    for var, dias in (("z500", (1, 3, 5)), ("t2m", (1, 5)), ("u10", (1, 5))):
        if var not in names:
            continue
        for k, d in enumerate(_dias(m, dias)):
            h = d * 24
            filas.append(
                [
                    t["variables"][var] if k == 0 else "",
                    _plazo(t, h),
                    _con_rango(t, *valor("mean_rmse", var, h), negrita=True),
                    _con_rango(t, *valor("det_rmse", var, h)),
                    corto(valor("persist_rmse", var, h)[0], t["decimal"]),
                    corto(valor("clim_rmse", var, h)[0], t["decimal"]),
                ]
            )
    encabezado = [c.format(m=miembros) for c in t["varas"]]
    salida += [f"### {t['titulos'][2]}", "", *_tabla(encabezado, filas), ""]
    filas = []
    for h in [x for x in (6, 24, 72, 120, 240) if x in leads]:
        celdas, lecturas = [], set()
        for var in ("z500", "t2m"):
            v, lo, hi = valor("spread_skill", var, h)
            celdas.append(_con_rango(t, v, lo, hi, ratio=True))
            if lo is not None and hi is not None:
                lecturas.add(t["lecturas"][0] if lo > 1 else t["lecturas"][1] if hi < 1 else t["lecturas"][2])
        filas.append([_plazo(t, h), *celdas, " / ".join(sorted(lecturas)) or "–"])
    salida += [f"### {t['titulos'][3]}", "", *_tabla(t["duda"], filas), ""]
    comp = _leer(runs / "comparacion" / "comparacion.json")
    if comp and comp.get("reference") in comp["strategies"]:
        ref = comp["strategies"][comp["reference"]]
        h = max(x for x in (120, 72, 24) if x in ref["lead_hours"])
        filas = []
        for name, r in comp["strategies"].items():
            i, c = r["lead_hours"].index(h), r["channels"].index("z500")
            cociente = t["cociente"].format(v=corto(float(np.asarray(r["spread_skill"])[i, c]), t["decimal"], ratio=True))
            if name == comp["reference"]:
                filas.append([ESTRATEGIAS[idioma].get(name, name), f"{t['referencia']}; {cociente}"])
                continue
            skill = 100 * (1.0 - float(np.asarray(r["crps"])[i, c]) / max(float(np.asarray(ref["crps"])[i, c]), 1e-12))
            band = r.get("intervals", {}).get("crpss")
            rango = "–" if not band else t["entre"].format(lo=f"{100 * float(np.asarray(band['lo'])[i, c]):.0f}%", hi=f"{100 * float(np.asarray(band['hi'])[i, c]):.0f}%")
            texto = t["mejor"] if skill >= 0 else t["peor"]
            filas.append([ESTRATEGIAS[idioma].get(name, name), f"{texto.format(v=f'{abs(skill):.0f}', rango=rango)}; {cociente}"])
        encabezado = [t["estrategias"][0], t["estrategias"][1].format(d=_plazo(t, h))]
        salida += [f"### {t['titulos'][4]}", "", *_tabla(encabezado, filas), ""]
    eventos = m.get("events", {}).get("t2m_p90", {}).get("regions", {})
    if eventos:
        dias = _dias(m, (1, 5, 10))
        filas = [[t["regiones"][r], *(t["de_cada"].format(v=_entero(eventos[r]["auc"][leads.index(d * 24)])) for d in dias)] for r in ("global", "sudamerica") if r in eventos]
        encabezado = t["eventos"] + [t["a_plazo"].format(p=_plazo(t, d * 24)) for d in dias]
        salida += [f"### {t['titulos'][5]}", "", *_tabla(encabezado, filas), ""]
    if "z500" in names and "det_rmse_por_inicio" in m and 72 in leads and 120 in leads:
        propios = [
            (t["modelos"]["control"], valor("det_rmse_por_inicio", "z500", 72)[0], valor("det_rmse_por_inicio", "z500", 120)[0]),
            (t["modelos"]["media"].format(m=miembros), valor("mean_rmse_por_inicio", "z500", 72)[0], valor("mean_rmse_por_inicio", "z500", 120)[0]),
        ]
        todos = [(t["modelos"][k], a, b) for k, a, b in PUBLICADOS] + propios
        filas = []
        for nombre, a, b in sorted(todos, key=lambda x: -x[1]):
            propio = nombre.startswith("**")
            filas.append([nombre, *(f"**{corto(v)}**" if propio else corto(v) for v in (a, b))])
        salida += [f"### {t['titulos'][6]}", "", *_tabla(t["weatherbench"], filas), ""]
    return "\n".join(salida)


def _entero(x: float | None) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.0f}"


def filas_tecnico(runs: str | Path) -> str:
    runs = Path(runs)
    m = _leer(runs / "evaluacion" / "metrics.json")
    if m is None:
        return ""
    names, leads = m["channels"], m["lead_hours"]
    fuente = "`runs/evaluacion/metrics.json`"

    def serie(key: str, var: str, dias: tuple[int, ...], cifras: int = 3) -> str:
        return "; ".join(f"{d} d: {con_intervalo(*_valor(m, key, leads.index(d * 24), names.index(var)), cifras=cifras)}" for d in _dias(m, dias))

    filas = []
    for var in (v for v in ("z500", "t2m", "u10") if v in names):
        filas.append([f"RMSE de {var}, media del ensamble", serie("mean_rmse", var, (1, 3, 5, 10)), fuente])
        filas.append([f"RMSE de {var}, control", serie("det_rmse", var, (1, 3, 5, 10)), fuente])
        filas.append([f"RMSE de {var}, persistencia", serie("persist_rmse", var, (1, 3, 5, 10)), fuente])
        filas.append([f"RMSE de {var}, climatología", numero(_valor(m, "clim_rmse", leads.index(24), names.index(var))[0]), fuente])
    if "z500" in names:
        filas.append(["ACC del control en z500", serie("det_acc", "z500", (1, 3, 5, 10), 2), fuente])
        if "mean_gain_pct" in m:
            for var in (v for v in ("z500", "t2m", "u10") if v in names):
                filas.append([f"Mejora de RMSE de la media frente al control, {var} (%)", serie("mean_gain_pct", var, (1, 5, 10), 2), fuente])
        for var in (v for v in ("z500", "t2m") if v in names):
            filas.append([f"Dispersión sobre RMSE de la media, {var}", serie("spread_skill", var, (1, 3, 5, 10)), fuente])
        h = m.get("horizon_days")
        if h:
            band = m.get("intervals", {}).get("horizon_days", {})
            c = names.index("z500")
            for key, nombre in (("det_acc", "control"), ("mean_acc", "media")):
                lo = band.get(key, {}).get("lo", [None] * len(names))[c]
                hi = band.get(key, {}).get("hi", [None] * len(names))[c]
                filas.append([f"Horizonte útil de z500 (ACC sobre {numero(h['threshold'], 2)}), {nombre}, en días", con_intervalo(h[key][c], lo, hi, 2), fuente])
        if "det_rmse_por_inicio" in m:
            filas.append(["RMSE de z500 con la convención de WeatherBench 1, control", serie("det_rmse_por_inicio", "z500", (3, 5)), fuente])
            filas.append(["RMSE de z500 con la convención de WeatherBench 1, media", serie("mean_rmse_por_inicio", "z500", (3, 5)), fuente])
    eventos = m.get("events", {}).get("t2m_p90", {}).get("regions", {})
    for clave, region in (("global", "todo el planeta"), ("sudamerica", "Sudamérica")):
        if clave not in eventos:
            continue
        e = eventos[clave]
        dias = _dias(m, (1, 5, 10))
        filas.append([f"Área ROC de `t2m > p90`, {region}", "; ".join(f"{d} d: {numero(e['auc'][leads.index(d * 24)], 2)}" for d in dias), "`runs/evaluacion/eventos.csv`"])
        filas.append([f"Brier skill score de `t2m > p90`, {region}", "; ".join(f"{d} d: {numero(e['bss'][leads.index(d * 24)], 2)}" for d in dias), "ídem"])
        filas.append([f"Frecuencia observada de `t2m > p90` en el año de prueba, {region}", numero(e["base_rate"][leads.index(24)], 2), "ídem, columna `base_rate`"])
    cal = _leer(runs / "calibracion" / "comparacion.json")
    if cal and cal.get("mejor_escala") is not None:
        filas.append(["Escala de la perturbación inicial elegida con 2019", numero(cal["mejor_escala"], 2), "`runs/calibracion/mejor_escala.txt`"])
    salida = ["## Para pegar en TECNICO", "", f"Evaluación de {m['inits']} inicializaciones, {m['ensemble']['members']} miembros y escala {numero(m['ensemble'].get('ic_scale'), 2)}.", ""]
    return "\n".join(salida + _tabla(["Medición", "Resultado", "De dónde sale"], filas)) + "\n"
