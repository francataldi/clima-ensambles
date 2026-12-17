import argparse

import _path

from clima.comparar_modelos import comparison_table, load_results, load_side_files, save_models


def main() -> None:
    parser = argparse.ArgumentParser(description="compara varias evaluaciones (metrics.json) sobre las mismas fechas: error de la media, CRPS y dispersion/error por plazo")
    parser.add_argument("--metrics", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--variables", nargs="+", default=["z500", "t850", "t2m", "u10"])
    parser.add_argument("--title", default="Comparación de modelos")
    parser.add_argument("--out", default="runs/modelos")
    args = parser.parse_args()
    results = load_results(args.metrics, args.labels)
    labels = list(results)
    per_init = load_side_files(args.metrics, labels, "por_inicio.npz")
    zonal = load_side_files(args.metrics, labels, "por_latitud.npz")
    out = save_models(results, args.out, tuple(args.variables), args.title, per_init, zonal)
    for row in comparison_table(results, tuple(args.variables)):
        if row["variable"] == args.variables[0]:
            print(f"{row['modelo']:>14} | {row['variable']} | {row['dias']:>2} d | rmse media {row['mean_rmse']} [{row['mean_rmse_lo']}, {row['mean_rmse_hi']}] | crps {row['crps']}")
    print(f"resultados en {out}")


if __name__ == "__main__":
    main()
