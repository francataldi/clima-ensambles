from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .data.store import Era5Store
from .ensemble import EnsembleConfig
from .events import EVENTS, load_thresholds
from .forecast import BUENOS_AIRES, KELVIN, forecast
from .metrics import bilinear
from .models.forecaster import Forecaster
from .plots import INK, INK_2, MUTED, SERIES, SURFACE, figure, header, theme

PASOS_POR_DIA = 4
CHANCE_NORMAL = 0.1
CHANCE_CLARA = 0.5
EVENTO_P90 = EVENTS["t2m_p90"]
MESES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre")


def en_punto(store: Era5Store, campo: np.ndarray, punto: tuple[float, float] = BUENOS_AIRES) -> np.ndarray:
    return bilinear(campo, store.lat, store.lon, *punto)


def anomalias(store: Era5Store, indices: np.ndarray, punto: tuple[float, float] = BUENOS_AIRES) -> np.ndarray:
    if store.climatology is None:
        raise ValueError("faltan las estadisticas climatologicas: corre scripts/compute_stats.py")
    c = store.index("t2m")
    indices = np.asarray(indices, dtype=np.int64)
    valores = en_punto(store, np.asarray(store.fields[indices, c], dtype=np.float64), punto)
    normales = np.array([en_punto(store, store.climatology_at(int(t))[c], punto) for t in indices], dtype=np.float64)
    return valores - normales


def elegir_pico(store: Era5Store, start: str, end: str, punto: tuple[float, float] = BUENOS_AIRES, pico: str | None = None) -> int:
    if pico is not None:
        hits = np.flatnonzero(store.times == np.datetime64(pico, "s"))
        if len(hits) == 0:
            raise ValueError(f"{pico} no esta en los datos")
        return int(hits[0])
    idx = store.time_range(start, end)
    if len(idx) == 0:
        raise ValueError(f"no hay datos entre {start} y {end}")
    return int(idx[np.argmax(anomalias(store, idx, punto))])


def umbral_del_pico(store: Era5Store, t: int, punto: tuple[float, float] = BUENOS_AIRES, umbral_c: float | None = None, verbose: bool = True) -> float:
    if umbral_c is not None:
        return float(umbral_c)
    mes, hora = store.clim_index(t)
    campo = load_thresholds(store, [EVENTO_P90], verbose=verbose)[EVENTO_P90.key][mes, hora]
    return float(en_punto(store, campo, punto)) - KELVIN


def resumen_escenarios(valores: np.ndarray, umbral_c: float) -> dict:
    valores = np.asarray(valores, dtype=np.float64)
    p10, p90 = np.percentile(valores, [10, 90])
    return {
        "chance": round(float((valores > umbral_c).mean()), 3),
        "media_c": round(float(valores.mean()), 2),
        "p10_c": round(float(p10), 2),
        "p90_c": round(float(p90), 2),
        "control_c": round(float(valores[0]), 2),
    }


def _hora(ts: np.datetime64) -> str:
    return str(np.datetime64(ts, "h"))


def _consola(valor: float) -> str:
    return f"{valor:.1f} C"


def dias_antes(k: int) -> str:
    return "1 día antes" if k == 1 else f"{k} días antes"


def estudiar_caso(
    models: list[Forecaster],
    store: Era5Store,
    start: str,
    end: str,
    ens: EnsembleConfig,
    device: torch.device,
    dias: int = 7,
    punto: tuple[float, float] = BUENOS_AIRES,
    pico: str | None = None,
    umbral_c: float | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    t = elegir_pico(store, start, end, punto, pico)
    c = store.index("t2m")
    observado = float(en_punto(store, np.asarray(store.fields[t, c], dtype=np.float64), punto)) - KELVIN
    anomalia = float(anomalias(store, np.array([t]), punto)[0]) if store.climatology is not None else None
    umbral = umbral_del_pico(store, t, punto, umbral_c, verbose)
    if verbose:
        extra = "" if anomalia is None else f" ({anomalia:+.1f} C sobre lo normal)"
        print(f"pico {_hora(store.times[t])}: {_consola(observado)}{extra} | umbral {_consola(umbral)}", flush=True)
    anticipaciones, salteadas = [], []
    for k in range(dias, 0, -1):
        inicio = store.times[t] - np.timedelta64(k, "D")
        etiqueta = dias_antes(k).replace("í", "i")
        if not (store.times == inicio).any():
            salteadas.append({"dias": k, "inicio": _hora(inicio)})
            if verbose:
                print(f"{etiqueta}: el arranque {_hora(inicio)} esta fuera de los datos, se saltea", flush=True)
            continue
        pasos = PASOS_POR_DIA * k
        _, phys = forecast(models, store, str(inicio), pasos, ens, device, seed + k)
        fila = {"dias": k, "inicio": _hora(inicio), **resumen_escenarios(en_punto(store, phys[:, pasos, c], punto) - KELVIN, umbral)}
        anticipaciones.append(fila)
        if verbose:
            print(
                f"{etiqueta} (arranque {fila['inicio']}): {round(100 * fila['chance'])}% de chance | promedio {_consola(fila['media_c'])}"
                f" | 8 de cada 10 entre {_consola(fila['p10_c'])} y {_consola(fila['p90_c'])} | control {_consola(fila['control_c'])}",
                flush=True,
            )
    if not anticipaciones:
        raise ValueError("ninguna anticipacion tiene su arranque dentro de los datos")
    return {
        "punto": [float(punto[0]), float(punto[1])],
        "pico": _hora(store.times[t]),
        "observado_c": round(observado, 2),
        "anomalia_c": None if anomalia is None else round(anomalia, 2),
        "umbral": "fijo" if umbral_c is not None else "p90",
        "umbral_c": round(umbral, 2),
        "dias": int(dias),
        "miembros": int(ens.members),
        "ic_scale": float(ens.ic_scale),
        "semilla": int(seed),
        "anticipaciones": anticipaciones,
        "salteadas": salteadas,
    }


def guardar_caso(caso: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "caso.json"
    path.write_text(json.dumps(caso, indent=2))
    return path


def grados(valor: float) -> str:
    return f"{valor:.1f}".removesuffix(".0").replace(".", ",").replace("-", "−") + " °C"


def _porcentaje(fila: dict) -> str:
    return f"{round(100 * fila['chance'])}%"


def _frases(caso: dict) -> tuple[str, str]:
    if caso["umbral"] == "p90":
        return "calor fuera de lo común", "no hubo calor fuera de lo común"
    return f"pasar {grados(caso['umbral_c'])}", f"no se pasaron los {grados(caso['umbral_c'])}"


def titular(caso: dict) -> str:
    evento, no_paso = _frases(caso)
    filas = sorted(caso["anticipaciones"], key=lambda f: f["dias"])
    mejor = max(filas, key=lambda f: f["chance"])
    if caso["observado_c"] <= caso["umbral_c"]:
        return f"Al final {no_paso}: el pronóstico daba como mucho {_porcentaje(mejor)} de chance"
    desde = None
    for fila in filas:
        if fila["chance"] < CHANCE_CLARA:
            break
        desde = fila
    if desde is None and mejor["chance"] == 0:
        return f"No lo vio venir: ningún pronóstico le daba chance de {evento}"
    if desde is None:
        return f"No lo vio venir con claridad: la chance de {evento} nunca pasó de {_porcentaje(mejor)}"
    if desde["dias"] == 1:
        return f"Recién 1 día antes dio {_porcentaje(desde)} de chance de {evento}"
    return f"A {desde['dias']} días ya daba {_porcentaje(desde)} de chance de {evento}"


def es_buenos_aires(punto: list[float] | tuple[float, float]) -> bool:
    return tuple(round(float(p), 4) for p in punto) == BUENOS_AIRES


def lugar(punto: list[float] | tuple[float, float]) -> str:
    if es_buenos_aires(punto):
        return "Buenos Aires"
    lat, lon = punto
    return f"{abs(lat):g}° {'S' if lat < 0 else 'N'}, {abs(lon):g}° {'O' if lon < 0 else 'E'}".replace(".", ",")


def fecha_legible(texto: str, hora_argentina: bool = False) -> str:
    ts = np.datetime64(texto, "h") - np.timedelta64(3 if hora_argentina else 0, "h")
    s = str(ts)
    zona = "hora argentina" if hora_argentina else "hora UTC"
    return f"{int(s[8:10])} de {MESES[int(s[5:7]) - 1]} de {s[:4]} a las {int(s[11:13])} h ({zona})"


def _separar(a: float, b: float, minimo: float) -> tuple[float, float]:
    if abs(a - b) >= minimo:
        return a, b
    medio = (a + b) / 2
    return (medio + minimo / 2, medio - minimo / 2) if a >= b else (medio - minimo / 2, medio + minimo / 2)


def graficar_caso(caso: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = caso["dias"]
    filas = {f["dias"]: f for f in caso["anticipaciones"]}
    ks = list(range(n, 0, -1))
    x = np.arange(n, dtype=np.float64)
    hechas = [i for i, k in enumerate(ks) if k in filas]
    xs = x[hechas]
    sel = [filas[ks[i]] for i in hechas]
    chance = np.array([100.0 * f["chance"] for f in sel])
    media = np.array([f["media_c"] for f in sel])
    p10 = np.array([f["p10_c"] for f in sel])
    p90 = np.array([f["p90_c"] for f in sel])
    observado, umbral = caso["observado_c"], caso["umbral_c"]
    evento, _ = _frases(caso)
    izquierda, fin, rotulo, derecha = -0.6, n - 0.55, n - 0.45, n + 0.75
    with theme():
        fig, axes = figure(2, 1, (9.0, 2.7), header=1.05)
        a1, a2 = axes[0, 0], axes[1, 0]
        a1.bar(xs, chance, width=0.6, color=SERIES[7], zorder=2)
        if caso["umbral"] == "p90":
            a1.hlines(100 * CHANCE_NORMAL, izquierda, fin, color=INK_2, ls=":", lw=1.3, zorder=3)
            a1.text(rotulo, 100 * CHANCE_NORMAL, "lo normal\npara la fecha", ha="left", va="center", fontsize=8, color=INK_2, linespacing=1.1)
        for xi, ci in zip(xs, chance, strict=True):
            a1.text(xi, ci + 2.5, f"{round(ci)}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK, zorder=4, bbox={"fc": SURFACE, "ec": "none", "pad": 1.0})
        for i, k in enumerate(ks):
            if k not in filas:
                a1.text(x[i], 2.5, "sin datos", ha="center", va="bottom", fontsize=8, color=MUTED, zorder=4, bbox={"fc": SURFACE, "ec": "none", "pad": 1.0})
        a1.set_ylim(0, 115)
        a1.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        a1.set_title(f"Chance de {evento} ese día")
        a2.bar(xs, p90 - p10, bottom=p10, width=0.6, color=SERIES[0], alpha=0.28, lw=0)
        a2.plot(xs, media, color=SERIES[0], marker="o", ms=5, lw=1.6)
        a2.hlines(observado, izquierda, fin, color=INK, lw=1.8)
        a2.hlines(umbral, izquierda, fin, color=SERIES[7], ls="--", lw=1.2)
        valores = np.concatenate([p10, p90, [observado, umbral]])
        bajo, alto = float(valores.min()), float(valores.max())
        margen = 0.12 * (alto - bajo) + 0.5
        a2.set_ylim(bajo - margen, alto + margen)
        rango = alto - bajo + 2 * margen
        y_obs, y_umbral = _separar(observado, umbral, 0.2 * rango)
        a2.text(rotulo, y_obs, f"lo que pasó\n{grados(observado)}", ha="left", va="center", fontsize=8, fontweight="bold", color=INK, linespacing=1.1)
        nombre = "umbral de calor" if caso["umbral"] == "p90" else "umbral"
        a2.text(rotulo, y_umbral, f"{nombre}\n{grados(umbral)}", ha="left", va="center", fontsize=8, color=SERIES[7], linespacing=1.1)
        a2.yaxis.set_major_locator(MaxNLocator(integer=True))
        a2.set_ylabel("temperatura (°C)")
        a2.set_title("Temperatura que pronosticaba para ese momento")
        a2.set_xlabel("días de anticipación")
        for ax in (a1, a2):
            ax.set_xticks(x, [dias_antes(k) for k in ks])
            ax.set_xlim(izquierda, derecha)
            ax.grid(axis="x", visible=False)
        handles = [Patch(color=SERIES[0], alpha=0.28, lw=0), Line2D([], [], color=SERIES[0], marker="o", ms=5, lw=1.6)]
        labels = ["rango probable (8 de cada 10 escenarios)", "promedio de los escenarios"]
        cuando = fecha_legible(caso["pico"], es_buenos_aires(caso["punto"]))
        subtitle = f"{lugar(caso['punto'])} · {cuando} · cada columna es un pronóstico de {caso['miembros']} escenarios que arrancó esos días antes"
        header(fig, titular(caso), subtitle, handles, labels)
        path = out / "caso_ola_de_calor.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return path
