from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .evaluate import BANDS
from .metrics import bootstrap_means, bootstrap_weights, percentile_interval
from .plots import AXIS, MUTED, SERIES, figure, header, theme

ROWS = (("mean_rmse", "error de la media (RMSE)"), ("crps", "CRPS"), ("spread_skill", "dispersión / error"))
DAYS = (1, 3, 5, 10)
GAINS = {"mejora_rmse": "mejora del error de la media", "mejora_crps": "mejora de CRPS", "mejora_rmse_polos": "mejora del error de la media\nal norte de 60° N y al sur de 60° S"}


def load_results(paths: list[str | Path], labels: list[str] | None = None) -> dict[str, dict]:
    labels = labels or [Path(p).parent.name for p in paths]
    if len(labels) != len(paths):
        raise ValueError("hace falta una etiqueta por cada metrics.json")
    out = {}
    for label, path in zip(labels, paths, strict=True):
        out[label] = json.loads(Path(path).read_text(encoding="utf-8"))
    return out


def load_side_files(paths: list[str | Path], labels: list[str], name: str) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for label, path in zip(labels, paths, strict=True):
        side = Path(path).parent / name
        if side.exists():
            with np.load(side) as z:
                out[label] = {k: np.asarray(z[k]) for k in z.files}
    return out


def _gain_samples(own: dict, base: dict, weights: np.ndarray | None) -> dict[str, np.ndarray]:
    def mean(values: np.ndarray) -> np.ndarray:
        return values.mean(axis=0)[None] if weights is None else bootstrap_means(values, weights)

    out = {
        "mejora_rmse": 1.0 - np.sqrt(mean(own["mean_mse"])) / np.maximum(np.sqrt(mean(base["mean_mse"])), 1e-12),
        "mejora_crps": 1.0 - mean(own["crps"]) / np.maximum(mean(base["crps"]), 1e-12),
    }
    if "mean_mse_bandas" in own and "mean_mse_bandas" in base:
        b = list(BANDS).index("polos")
        out["mejora_rmse_polos"] = 1.0 - np.sqrt(mean(own["mean_mse_bandas"][..., b])) / np.maximum(np.sqrt(mean(base["mean_mse_bandas"][..., b])), 1e-12)
    return out


def paired_gains(results: dict[str, dict], per_init: dict[str, dict], seed: int = 0, level: float = 0.95) -> dict:
    labels = list(results)
    reference = labels[0]
    base = per_init.get(reference)
    out = {"referencia": reference, "modelos": {}, "omitidos": {}}
    for label in labels[1:]:
        own = per_init.get(label)
        if base is None or own is None:
            out["omitidos"][label] = "falta por_inicio.npz"
            continue
        if not np.array_equal(own["times"], base["times"]) or own["crps"].shape != base["crps"].shape:
            out["omitidos"][label] = "no son las mismas fechas"
            continue
        boot = results[reference].get("bootstrap", {})
        weights = bootstrap_weights(len(base["times"]), boot.get("block", 1), boot.get("reps", 1000), seed)
        point = _gain_samples(own, base, None)
        samples = _gain_samples(own, base, weights)
        gains = {}
        for key, values in samples.items():
            lo, hi = percentile_interval(values, level)
            gains[key] = {"valor": point[key][0], "lo": lo, "hi": hi}
        out["modelos"][label] = gains
    return out


def gains_table(results: dict[str, dict], gains: dict, variables: tuple[str, ...] = ("z500", "t850", "t2m", "u10")) -> list[dict]:
    rows = []
    reference = results[gains["referencia"]]
    leads = reference["lead_hours"]
    for label, metrics in gains["modelos"].items():
        for var in variables:
            if var not in reference["channels"]:
                continue
            c = reference["channels"].index(var)
            for day in DAYS:
                if day * 24 not in leads:
                    continue
                i = leads.index(day * 24)
                row = {"modelo": label, "referencia": gains["referencia"], "variable": var, "dias": day}
                for key, band in metrics.items():
                    row[key] = f"{100 * band['valor'][i, c]:.3g}"
                    row[f"{key}_lo"] = f"{100 * band['lo'][i, c]:.3g}"
                    row[f"{key}_hi"] = f"{100 * band['hi'][i, c]:.3g}"
                rows.append(row)
    return rows


def plot_gains(results: dict[str, dict], gains: dict, out_dir: str | Path, variables: tuple[str, ...] = ("z500", "t850", "t2m", "u10")) -> Path | None:
    if not gains["modelos"]:
        return None
    out = Path(out_dir)
    reference = results[gains["referencia"]]
    variables = tuple(v for v in variables if v in reference["channels"])
    keys = [k for k in GAINS if all(k in m for m in gains["modelos"].values())]
    days = np.asarray(reference["lead_hours"])[1:] / 24.0
    with theme():
        fig, axes = figure(len(keys), len(variables), (3.6, 2.6), header=1.0)
        for j, var in enumerate(variables):
            c = reference["channels"].index(var)
            for k, (label, metrics) in enumerate(gains["modelos"].items()):
                color = SERIES[(k + 1) % len(SERIES)]
                for i, key in enumerate(keys):
                    band = metrics[key]
                    axes[i, j].plot(days, 100 * band["valor"][1:, c], color=color, lw=1.8, label=label)
                    axes[i, j].fill_between(days, 100 * band["lo"][1:, c], 100 * band["hi"][1:, c], color=color, alpha=0.18, lw=0)
            for i, key in enumerate(keys):
                axes[i, j].axhline(0.0, color=AXIS, lw=1.0, zorder=1)
                if j == 0:
                    axes[i, 0].set_ylabel(f"{GAINS[key]} (%)")
            axes[0, j].set_title(var)
            axes[-1, j].set_xlabel("plazo (días)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        header(fig, f"Cuánto mejora cada modelo frente a {gains['referencia']}", "arriba de 0 erra menos que la referencia · mismas fechas · bandas: bootstrap pareado 95%", handles, labels)
        path = out / "mejoras.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return path


def plot_latitudes(results: dict[str, dict], zonal: dict[str, dict], out_dir: str | Path, variables: tuple[str, ...] = ("z500", "t2m"), days: tuple[int, ...] = (1, 5, 10)) -> Path | None:
    zonal = {label: z for label, z in zonal.items() if label in results}
    if not zonal:
        return None
    out = Path(out_dir)
    first = results[next(iter(zonal))]
    variables = tuple(v for v in variables if v in first["channels"])
    days = tuple(d for d in days if all(d * 24 in results[label]["lead_hours"] for label in zonal))
    if not variables or not days:
        return None
    with theme():
        fig, axes = figure(len(variables), len(days), (3.4, 2.6), header=1.0)
        for k, label in enumerate(results):
            if label not in zonal:
                continue
            z = zonal[label]
            r = results[label]
            for i, var in enumerate(variables):
                c = r["channels"].index(var)
                for j, day in enumerate(days):
                    t = r["lead_hours"].index(day * 24)
                    axes[i, j].plot(z["lat"], z["mean_rmse"][t, c], color=SERIES[k % len(SERIES)], lw=1.8, label=label)
        for i, var in enumerate(variables):
            axes[i, 0].set_ylabel(f"{var}: error de la media")
            for j, day in enumerate(days):
                axes[i, j].axvspan(60, 90, color=MUTED, alpha=0.08, lw=0)
                axes[i, j].axvspan(-90, -60, color=MUTED, alpha=0.08, lw=0)
                axes[i, j].set_xlim(-90, 90)
                axes[i, j].set_xticks([-90, -60, -30, 0, 30, 60, 90])
                if i == 0:
                    axes[i, j].set_title(f"a {day} día" + ("s" if day > 1 else ""))
                if i == len(variables) - 1:
                    axes[i, j].set_xlabel("latitud (grados)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        header(fig, "Error según la latitud", "promedio sobre longitudes y fechas · sombreado: los casquetes polares", handles, labels)
        path = out / "latitudes.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return path


def _common_leads(results: dict[str, dict]) -> list[int]:
    leads = None
    for r in results.values():
        leads = list(r["lead_hours"]) if leads is None else [h for h in leads if h in r["lead_hours"]]
    return leads or []


def _series(r: dict, key: str, c: int, leads: list[int]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    idx = [r["lead_hours"].index(h) for h in leads]
    value = np.asarray(r[key], dtype=np.float64)[idx, c]
    band = r.get("intervals", {}).get(key)
    if not band:
        return value, None, None
    return value, np.asarray(band["lo"], dtype=np.float64)[idx, c], np.asarray(band["hi"], dtype=np.float64)[idx, c]


def comparison_table(results: dict[str, dict], variables: tuple[str, ...] = ("z500", "t850", "t2m", "u10")) -> list[dict]:
    leads = _common_leads(results)
    rows = []
    for label, r in results.items():
        for var in variables:
            if var not in r["channels"]:
                continue
            c = r["channels"].index(var)
            for day in DAYS:
                if day * 24 not in leads:
                    continue
                row = {"modelo": label, "variable": var, "dias": day}
                for key, _ in ROWS:
                    value, lo, hi = _series(r, key, c, [day * 24])
                    row[key] = f"{value[0]:.6g}"
                    row[f"{key}_lo"] = "" if lo is None else f"{lo[0]:.6g}"
                    row[f"{key}_hi"] = "" if hi is None else f"{hi[0]:.6g}"
                rows.append(row)
    return rows


def plot_models(results: dict[str, dict], out_dir: str | Path, variables: tuple[str, ...] = ("z500", "t850", "t2m", "u10"), title: str = "Comparación de modelos") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    leads = [h for h in _common_leads(results) if h > 0]
    days = np.asarray(leads) / 24.0
    first = next(iter(results.values()))
    variables = tuple(v for v in variables if all(v in r["channels"] for r in results.values()))
    with theme():
        fig, axes = figure(len(ROWS), len(variables), (3.6, 2.6), header=1.0)
        for j, var in enumerate(variables):
            for k, (label, r) in enumerate(results.items()):
                c = r["channels"].index(var)
                color = SERIES[k % len(SERIES)]
                for i, (key, _) in enumerate(ROWS):
                    value, lo, hi = _series(r, key, c, leads)
                    axes[i, j].plot(days, value, color=color, lw=1.8, label=label)
                    if lo is not None:
                        axes[i, j].fill_between(days, lo, hi, color=color, alpha=0.18, lw=0)
            axes[0, j].set_title(var)
            axes[-1, j].set_xlabel("plazo (días)")
            axes[2, j].axhline(1.0, color=MUTED, ls="--", lw=1.0)
        for i, (_, name) in enumerate(ROWS):
            axes[i, 0].set_ylabel(name)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        level = " · bandas: bootstrap 95%" if "intervals" in first else ""
        header(fig, title, f"{first['inits']} inicializaciones · {first['ensemble']['members']} miembros · mismas fechas{level}", handles, labels)
        path = out / "modelos.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return path


def _write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_models(
    results: dict[str, dict],
    out_dir: str | Path,
    variables: tuple[str, ...] = ("z500", "t850", "t2m", "u10"),
    title: str = "Comparación de modelos",
    per_init: dict[str, dict] | None = None,
    zonal: dict[str, dict] | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "modelos.csv", comparison_table(results, variables))
    plot_models(results, out, variables, title)
    if per_init and len(results) > 1:
        gains = paired_gains(results, per_init)
        _write_csv(out / "mejoras.csv", gains_table(results, gains, variables))
        plot_gains(results, gains, out, variables)
        for label, reason in gains["omitidos"].items():
            print(f"sin comparacion pareada para {label}: {reason}")
    if zonal:
        plot_latitudes(results, zonal, out, tuple(v for v in ("z500", "t2m") if v in variables) or variables[:2])
    return out
