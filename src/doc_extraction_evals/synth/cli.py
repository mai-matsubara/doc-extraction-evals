"""``dex-generate``: write a synthetic document set for a pack split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from doc_extraction_evals.docset import fingerprint, write_docset
from doc_extraction_evals.pack import PACKS_DIR, load_pack
from doc_extraction_evals.synth import invoices
from doc_extraction_evals.synth.scan import scan_docset

GENERATORS = {"invoices": invoices.generate}


def generate_split(
    pack_name: str,
    split: str,
    out: str | Path,
    *,
    seed: int | None = None,
    count: int | None = None,
) -> Path:
    pack = load_pack(pack_name)
    if pack.source.kind != "synthetic" or pack.source.generator not in GENERATORS:
        raise SystemExit(f"pack {pack.name!r} has no synthetic generator")
    spec = pack.source.splits.get(split)
    if spec is None and (seed is None or count is None):
        raise SystemExit(f"split {split!r} is not in the pack; pass --seed and --count")
    seed = seed if seed is not None else spec.seed
    count = count if count is not None else spec.count
    items = GENERATORS[pack.source.generator](seed, count, pack.tag)
    return write_docset(out, items)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", default="invoices")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, help="override the split's seed (held-out sets)")
    ap.add_argument("--count", type=int, help="override the split's document count")
    ap.add_argument("--out", help="output folder (default data/<pack>-<split>)")
    ap.add_argument(
        "--scan",
        action="store_true",
        help="also write a scan-like, image-only copy to <out>-scan (ADR-0009)",
    )
    ap.add_argument(
        "--write-fingerprint",
        action="store_true",
        help="record hashes in packs/<pack>/expected/<split>.json (after an intended change)",
    )
    args = ap.parse_args(argv)
    out = args.out or f"data/{args.pack}-{args.split}"
    root = generate_split(args.pack, args.split, out, seed=args.seed, count=args.count)
    print(f"wrote {root}")
    if args.scan:
        seed = (
            args.seed
            if args.seed is not None
            else load_pack(args.pack).source.splits[args.split].seed
        )
        scanned = scan_docset(root, f"{root}-scan", seed=seed)
        print(f"wrote {scanned}")
    if args.write_fingerprint:
        target = PACKS_DIR / args.pack / "expected" / f"{args.split}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(fingerprint(root), indent=1, sort_keys=True) + "\n")
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
