import argparse
from pathlib import Path

import _path

from clima.resumen import copiar_publicables, resumir


def main() -> None:
    parser = argparse.ArgumentParser(description="junta en un markdown los numeros de runs/ que van al README y a TECNICO, y opcionalmente copia figuras y visor a docs/")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="runs/resumen.md")
    parser.add_argument("--copiar-a", default=None, help="carpeta docs/ a la que copiar las figuras y el visor para publicar")
    args = parser.parse_args()
    texto = resumir(args.runs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(texto, encoding="utf-8")
    print(f"resumen en {args.out}")
    if args.copiar_a:
        for path in copiar_publicables(args.runs, args.copiar_a):
            print(f"copiado {path}")


if __name__ == "__main__":
    main()
