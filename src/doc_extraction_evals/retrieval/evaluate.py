"""Score clause retrieval on CUAD contracts (ADR-0013).

For every contract and every category in the query file, the contract's
chunks are ranked with BM25 and compared with the passages CUAD marks for that
category. A chunk is relevant when its character range overlaps a marked
passage by at least one character.

Per (contract, category) with at least one marked passage:

- ``hit@k``: a relevant chunk is among the top k (what a later explanation
  step needs: it fails by construction when this is 0);
- ``recall@k``: share of the marked passages that a top-k chunk overlaps;
- ``coverage@k``: share of the marked passages' non-space characters that lie
  inside the top-k chunks;
- ``rr``: 1 / rank of the first relevant chunk (MRR is its mean);
- ``chance_hit@k``: the expected ``hit@k`` of a random order of the same
  chunks, computed exactly: short contracts have few chunks, and there a top
  10 is most of the contract.

Pairs with no marked passage ("the contract has no such clause") are left out
of those means and counted apart. For them only the top-1 score is kept, to
see whether it separates "present" from "absent" (AUROC, no threshold).
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

import yaml

from doc_extraction_evals.public.cuad import CATEGORIES, Line, _doc_id, layout, sanitize
from doc_extraction_evals.retrieval.bm25 import BM25
from doc_extraction_evals.retrieval.chunks import Chunk, chunk_lines

KS = (1, 3, 5, 10)
KEEP_TOP = max(KS)


@dataclass
class Contract:
    doc_id: str
    title: str
    text: str
    lines: list[Line]
    # category -> marked passages [(start, end)]; [] when CUAD says there is none
    gold: dict[str, list[tuple[int, int]]]

    @property
    def pages(self) -> int:
        return self.lines[-1].page if self.lines else 1


def load_queries(path: str | Path) -> tuple[int, dict[str, str]]:
    """(version, {category: query}); the query is the name plus its description."""
    raw = yaml.safe_load(Path(path).read_text())
    queries = {name: f"{name}. {desc}" for name, desc in raw["queries"].items()}
    return int(raw["version"]), queries


def contract_from_cuad(item: dict) -> Contract:
    para = item["paragraphs"][0]
    text = sanitize(para["context"])
    gold: dict[str, list[tuple[int, int]]] = {}
    for qa in para["qas"]:
        category = qa["id"].rsplit("__", 1)[-1]
        spans = []
        if not qa.get("is_impossible"):
            for a in qa.get("answers", []):
                span = (a["answer_start"], a["answer_start"] + len(a["text"]))
                if span[1] > span[0] and span not in spans:
                    spans.append(span)
        gold[category] = sorted(spans)
    return Contract(_doc_id(item["title"]), item["title"], text, layout(text), gold)


def _same_as_imported(contract: Contract, entry: dict, gold: dict) -> bool:
    """Whether ``contract`` is the one ``dex-import`` wrote under this id.

    Document ids are cut to 60 characters, so a few CUAD titles share one; the
    page count and the gold values of the pack's fields tell them apart.
    """
    if contract.pages != entry["pages"]:
        return False
    for name, category in CATEGORIES.items():
        values = []
        for s, e in contract.gold.get(category, []):
            v = " ".join(contract.text[s:e].split())
            if v and v not in values:
                values.append(v)
        if sorted(values) != sorted(gold["fields"][name]["value"] or []):
            return False
    return True


def load_contracts(
    src: str | Path,
    docset: str | Path | None = None,
    limit: int | None = None,
    max_pages: int | None = None,
) -> list[Contract]:
    """Contracts from CUAD's JSON file, in file order.

    With ``docset``, only the contracts that ``dex-import`` put in that folder,
    so retrieval and extraction see the same set.
    """
    wanted: dict[str, tuple[dict, dict]] | None = None
    if docset is not None:
        root = Path(docset)
        wanted = {}
        for line in (root / "manifest.jsonl").read_text().splitlines():
            if line:
                entry = json.loads(line)
                gold = json.loads((root / "gold" / f"{entry['doc_id']}.json").read_text())
                wanted[entry["doc_id"]] = (entry, gold)
    out, found = [], set()
    for item in json.loads(Path(src).read_text())["data"]:
        if wanted is not None:
            doc_id = _doc_id(item["title"])
            if doc_id not in wanted or doc_id in found:
                continue
            contract = contract_from_cuad(item)
            if not _same_as_imported(contract, *wanted[doc_id]):
                continue
            found.add(doc_id)
        else:
            contract = contract_from_cuad(item)
        if max_pages and contract.pages > max_pages:
            continue
        out.append(contract)
        if limit and len(out) >= limit:
            break
    if wanted is not None and not (limit or max_pages) and len(found) < len(wanted):
        missing = sorted(set(wanted) - found)
        raise SystemExit(f"{len(missing)} docset contracts not found in {src}: {missing[:3]}")
    return out


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


def _gold_chars(text: str, spans: list[tuple[int, int]]) -> set[int]:
    return {p for s, e in spans for p in range(s, e) if not text[p].isspace()}


def score_pair(
    text: str, chunks: list[Chunk], ranking: list[tuple[int, float]], spans: list[tuple[int, int]]
) -> dict:
    """Metrics for one (contract, category) with marked passages ``spans``."""
    ranked = [chunks[i] for i, _ in ranking]
    relevant = [any(_overlaps((c.start, c.end), s) for s in spans) for c in ranked]
    first = next((r for r, rel in enumerate(relevant, start=1) if rel), None)
    gold_chars = _gold_chars(text, spans)
    out: dict = {
        "first_relevant_rank": first,
        "rr": 1 / first if first else 0.0,
        "relevant_ranks": [r for r, rel in enumerate(relevant, start=1) if rel],
    }
    n, r = len(ranked), sum(relevant)
    for k in KS:
        top = ranked[:k]
        out[f"hit@{k}"] = int(any(relevant[:k]))
        # expected hit@k of a random order of the same chunks (no sampling, no seed)
        out[f"chance_hit@{k}"] = 1 - math.comb(n - r, min(k, n)) / math.comb(n, min(k, n))
        hit_spans = sum(any(_overlaps((c.start, c.end), s) for c in top) for s in spans)
        out[f"recall@{k}"] = hit_spans / len(spans)
        covered = {p for p in gold_chars if any(c.start <= p < c.end for c in top)}
        out[f"coverage@{k}"] = len(covered) / len(gold_chars) if gold_chars else 0.0
    return out


def evaluate(
    contracts: list[Contract],
    queries: dict[str, str],
    query_version: int,
    max_chars: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict]:
    """One row per contract x category, in a fixed order (contracts, then queries)."""
    rows = []
    for contract in contracts:
        chunks = chunk_lines(contract.text, contract.lines, max_chars)
        index = BM25([contract.text[c.start : c.end] for c in chunks], k1=k1, b=b)
        for category, query in queries.items():
            row: dict = {
                "title": contract.title,
                "doc_id": contract.doc_id,
                "category": category,
                "query_version": query_version,
                "n_chunks": len(chunks),
            }
            if category not in contract.gold:
                row["status"] = "unlabelled"
                rows.append(row)
                continue
            spans = contract.gold[category]
            ranking = index.rank(query)
            row["status"] = "present" if spans else "absent"
            row["gold"] = [list(s) for s in spans]
            row["top1_score"] = round(ranking[0][1], 6) if ranking else 0.0
            row["top"] = [
                {**chunks[i].to_dict(), "rank": r, "score": round(score, 6)}
                for r, (i, score) in enumerate(ranking[:KEEP_TOP], start=1)
            ]
            if spans:
                row.update(score_pair(contract.text, chunks, ranking, spans))
            rows.append(row)
    return rows


def auroc(pos: list[float], neg: list[float]) -> float | None:
    """P(a random present score > a random absent score), ties count half."""
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


METRICS = [f"{m}@{k}" for m in ("hit", "chance_hit", "recall", "coverage") for k in KS] + ["rr"]


def _block(rows: list[dict]) -> dict:
    present = [r for r in rows if r["status"] == "present"]
    absent = [r for r in rows if r["status"] == "absent"]
    out: dict = {
        "present": len(present),
        "absent": len(absent),
        "unlabelled": sum(r["status"] == "unlabelled" for r in rows),
    }
    for m in METRICS:
        out[m] = statistics.fmean(r[m] for r in present) if present else None
    pos = [r["top1_score"] for r in present]
    neg = [r["top1_score"] for r in absent]
    out["top1_median_present"] = statistics.median(pos) if pos else None
    out["top1_median_absent"] = statistics.median(neg) if neg else None
    out["top1_auroc"] = auroc(pos, neg)
    return out


def summarize(rows: list[dict]) -> dict:
    categories = list(dict.fromkeys(r["category"] for r in rows))
    per = {c: _block([r for r in rows if r["category"] == c]) for c in categories}
    with_present = [b for b in per.values() if b["present"]]
    macro = {
        m: statistics.fmean(b[m] for b in with_present) if with_present else None for m in METRICS
    }
    aucs = [b["top1_auroc"] for b in per.values() if b["top1_auroc"] is not None]
    macro["top1_auroc"] = statistics.fmean(aucs) if aucs else None
    return {
        "contracts": len({r["title"] for r in rows}),
        "micro": _block(rows),
        "macro": macro,
        "categories": per,
    }


def _fmt(v: float | None) -> str:
    return "–" if v is None else f"{v:.3f}"


def summary_markdown(summary: dict) -> str:
    cols = [f"recall@{k}" for k in KS] + ["rr"] + [f"coverage@{k}" for k in KS] + ["top1_auroc"]
    heads = [f"R@{k}" for k in KS] + ["MRR"] + [f"cov@{k}" for k in KS] + ["AUROC top-1"]
    lines = [
        "| category | with clause | without | " + " | ".join(heads) + " |",
        "|---" * (3 + len(heads)) + "|",
    ]
    for name, block in summary["categories"].items():
        vals = " | ".join(_fmt(block[c]) for c in cols)
        lines.append(f"| {name} | {block['present']} | {block['absent']} | {vals} |")
    micro, macro = summary["micro"], summary["macro"]
    vals = " | ".join(_fmt(micro[c]) for c in cols)
    lines.append(f"| **all pairs** | {micro['present']} | {micro['absent']} | {vals} |")
    vals = " | ".join(_fmt(macro[c]) for c in cols)
    lines.append(f"| **mean of categories** | | | {vals} |")
    return "\n".join(lines) + "\n"
