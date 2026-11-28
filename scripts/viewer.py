import argparse
from pathlib import Path

import _path

from clima.ensemble import STRATEGIES
from clima.viewer import DEFAULT_VARIABLES, VARIABLES, Viewer, check_data_file, forecast_viewer, read_meta, rebuild_viewer

TITLE = "El clima de los próximos 10 días, según una IA"
DESCRIPTION = "Una red neuronal pronostica el clima de todo el planeta y muestra 20 futuros posibles. Tocá cualquier punto del mapa y compará con lo que pasó de verdad."
PAGE = "https://francataldi.github.io/clima-ensambles/"
ABOUT = (
    "Una red AFNO, de la familia de FourCastNet, aprendió de 28 años de datos reales de la atmósfera (ERA5, 1990-2017) "
    "cómo cambia el clima cada 6 horas, y pronostica los próximos días encadenando pasos de a uno."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="genera un visor HTML del pronostico por ensamble: autocontenido (un solo archivo) o con los datos aparte (--data-file)")
    parser.add_argument("--checkpoints", nargs="+", default=None)
    parser.add_argument("--data", default="data/era5_64x32")
    parser.add_argument("--init", default="2020-12-28T00")
    parser.add_argument("--steps", type=int, default=40, help="pasos de 6 h a pronosticar (40 = 10 dias)")
    parser.add_argument("--every", type=int, default=2, help="se guarda un cuadro cada tantos pasos de 6 h")
    parser.add_argument("--members", type=int, default=20)
    parser.add_argument("--strategy", default="auto", choices=["auto", *STRATEGIES])
    parser.add_argument("--ic-scale", type=float, default=0.5)
    parser.add_argument("--variables", nargs="+", default=list(DEFAULT_VARIABLES), choices=list(VARIABLES))
    parser.add_argument("--title", default=TITLE)
    parser.add_argument("--truth-label", default="ERA5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-gzip", action="store_true")
    parser.add_argument("--repo", default="https://github.com/francataldi/clima-ensambles", help="link al repositorio que aparece en el visor")
    parser.add_argument("--about", default=ABOUT, help="texto que explica el modelo en la presentacion del visor")
    parser.add_argument("--description", default=DESCRIPTION, help="texto de la vista previa cuando se comparte el link")
    parser.add_argument("--page-url", default=PAGE, help="direccion publica del visor, para la vista previa al compartirlo")
    parser.add_argument("--image-url", default=PAGE + "img/visor.jpg", help="imagen de la vista previa al compartirlo")
    parser.add_argument("--rebuild", default=None, help="visor ya generado (de un solo archivo o con datos aparte): lo vuelve a armar con la plantilla actual sin correr el modelo")
    parser.add_argument("--data-file", default=None, help="deja los datos en un archivo aparte con este nombre, al lado del HTML (por ejemplo visor.bin); el HTML necesita abrirse desde un servidor")
    parser.add_argument("--out", default="runs/visor/visor.html")
    args = parser.parse_args()
    if args.data_file:
        try:
            check_data_file(args.data_file)
        except ValueError as err:
            parser.error(str(err))
    extra = {"repo": args.repo or None, "model_text": args.about or None, "description": args.description or None, "page_url": args.page_url or None, "image_url": args.image_url or None}
    if args.rebuild:
        source = Path(args.rebuild)
        html = source.read_text(encoding="utf-8")
        meta = read_meta(html)
        subtitle = plain_subtitle(meta["members"], len(meta["lon"]), len(meta["lat"]))
        write(rebuild_viewer(html, source.parent, args.data_file, title=args.title, subtitle=subtitle, **extra), Path(args.out))
        return
    if not args.checkpoints:
        parser.error("hace falta --checkpoints o --rebuild")
    import torch

    from clima.data.store import Era5Store
    from clima.ensemble import STRATEGY_LABELS, EnsembleConfig, strategy_available, strategy_config
    from clima.train import load_members

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    store = Era5Store(args.data)
    models = load_members(args.checkpoints, device)
    name = args.strategy
    if name == "auto":
        name = "ci+ruido" if strategy_available("ci+ruido", models) is None else "ci"
    reason = strategy_available(name, models)
    if reason:
        raise SystemExit(f"la estrategia {name} no esta disponible: {reason}")
    ens = strategy_config(name, EnsembleConfig(members=args.members, ic_scale=args.ic_scale, batch=min(args.members, 25)))
    subtitle = plain_subtitle(args.members, len(store.lon), len(store.lat)) + f" · {STRATEGY_LABELS[name]}"
    viewer = forecast_viewer(
        models, store, args.init, args.steps, args.every, ens, tuple(args.variables), device, args.seed, args.title, subtitle, args.truth_label, not args.no_gzip, extra=extra, data_file=args.data_file
    )
    write(viewer, Path(args.out))


def plain_subtitle(members: int, width: int, height: int) -> str:
    return f"{members} futuros posibles calculados por una red neuronal · mapa de {width}×{height} puntos"


def size_text(path: Path) -> str:
    size = path.stat().st_size
    return f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.0f} kB"


def write(viewer: Viewer, out: Path) -> None:
    page, *data = viewer.write(out)
    print(f"visor en {page} ({size_text(page)})" + "".join(f", datos en {path} ({size_text(path)})" for path in data))


if __name__ == "__main__":
    main()
