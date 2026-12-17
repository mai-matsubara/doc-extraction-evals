"""``dex-import``: convert a downloaded public dataset into a document set.

    uv run dex-import cord --src ~/Downloads/CORD/test --out data/cord-test --limit 50
    uv run dex-import cuad --src ~/Downloads/CUAD_v1/CUAD_v1.json --out data/cuad --limit 20

Nothing is downloaded here: get the data from the dataset's own page and
follow its license. Output folders under data/ are ignored by git.
"""

from __future__ import annotations

import argparse

from doc_extraction_evals.pack import load_pack
from doc_extraction_evals.public.cord import import_cord
from doc_extraction_evals.public.cuad import import_cuad


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dataset", choices=["cord", "cuad"])
    ap.add_argument("--src", required=True, help="downloaded folder (cord) or JSON file (cuad)")
    ap.add_argument("--out", help="output folder (default data/<dataset>)")
    ap.add_argument("--limit", type=int, help="convert at most this many documents")
    ap.add_argument("--max-pages", type=int, help="cuad: skip contracts longer than this")
    args = ap.parse_args(argv)
    pack = load_pack(args.dataset)
    out = args.out or f"data/{args.dataset}"
    if args.dataset == "cord":
        root = import_cord(args.src, out, pack.tag, args.limit)
    else:
        root = import_cuad(args.src, out, pack.tag, args.limit, args.max_pages)
    print(f"wrote {root}")


if __name__ == "__main__":
    main()
