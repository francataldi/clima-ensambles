import argparse

import _path
import torch

from clima.caso import estudiar_caso, graficar_caso, guardar_caso
from clima.data.store import Era5Store
from clima.ensemble import EnsembleConfig
from clima.forecast import BUENOS_AIRES
from clima.train import load_members


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data", default="data/era5_64x32")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2020-12-31T18")
    parser.add_argument("--peak", default=None, help="instante del pico, por ejemplo 2020-01-25T18 (si falta se busca la mayor anomalia de t2m entre --start y --end)")
    parser.add_argument("--lat", type=float, default=BUENOS_AIRES[0])
    parser.add_argument("--lon", type=float, default=BUENOS_AIRES[1])
    parser.add_argument("--days", type=int, default=7, help="anticipaciones de 1 a N dias")
    parser.add_argument("--members", type=int, default=50)
    parser.add_argument("--batch", type=int, default=25)
    parser.add_argument("--ic-scale", type=float, default=0.5)
    parser.add_argument("--threshold-c", type=float, default=None, help="umbral fijo en grados (si falta se usa el percentil 90 del mes y la hora del pico)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="runs/caso")
    args = parser.parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    store = Era5Store(args.data)
    models = load_members(args.checkpoints, device)
    ens = EnsembleConfig(members=args.members, ic_scale=args.ic_scale, batch=args.batch)
    caso = estudiar_caso(
        models,
        store,
        args.start,
        args.end,
        ens,
        device,
        dias=args.days,
        punto=(args.lat, args.lon),
        pico=args.peak,
        umbral_c=args.threshold_c,
        seed=args.seed,
    )
    guardar_caso(caso, args.out)
    graficar_caso(caso, args.out)
    print(f"resultados en {args.out}")


if __name__ == "__main__":
    main()
