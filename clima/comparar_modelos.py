from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .plots import MUTED, SERIES, figure, header, theme

ROWS = (("mean_rmse", "error de la media (RMSE)"), ("crps", "CRPS"), ("spread_skill", "dispersión / error"))
DAYS = (1, 3, 5, 10)


def load_results(paths: list[str | Path], labels: list[str] | None = None) -> dict[str, dict]:
    labels = labels or [Path(p).parent.name for p in paths]
    if len(labels) != len(paths):
        raise ValueError("hace falta una etiqueta por cada metrics.json")
    out = {}
    for label, path in zip(labels, paths, strict=True):
        out[label] = json.loads(Path(path).read_text(encoding="utf-8"))
    return out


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


def save_models(results: dict[str, dict], out_dir: str | Path, variables: tuple[str, ...] = ("z500", "t850", "t2m", "u10"), title: str = "Comparación de modelos") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = comparison_table(results, variables)
    if rows:
        with open(out / "modelos.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot_models(results, out, variables, title)
    return out
