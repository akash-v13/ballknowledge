"""
ingestion/audit_plays.py — Score extracted plays against the exact PDF geometry.

`vector_geometry` reads positions and arrows directly from the PDF, so it can
serve as an answer key for anything a model extracted by looking at the page.
This script compares the two and reports, per season:

  position error   feet between where the YAML puts a player and where the
                   playbook drew them (a court is 50 ft wide; 3 ft is a stride)
  action match     how many drawn arrows / screens the YAML recorded with the
                   right type, the right player and the right target

Use it before trusting a new extraction run, and to compare models or prompts.

Run:
    python -m ingestion.audit_plays                      # audit plays/**.yaml
    python -m ingestion.audit_plays --worst 20           # list the worst plays
    python -m ingestion.audit_plays --plays-dir other/   # audit another run
"""

import argparse
import json
import pathlib
import re
import statistics
from collections import Counter, defaultdict

import yaml

from ingestion.vector_geometry import Diagram, dist, parse_page

ROOT = pathlib.Path(__file__).parent.parent
BOOKS = {
    "2018-19": ROOT / "data" / "playbook" / "2018-19-NBA-Playbook.pdf",
    "2022-23": ROOT / "data" / "playbook" / "2022-23 Lakers Playbook.pdf",
}
# Drawn mark -> the action name used in the play YAML files.
KIND_TO_ACTION = {
    "cut": "cut", "dribble": "dribble_to", "pass": "pass_to_role",
    "screen": "screen_for", "handoff": "handoff_to",
}
TARGETED = {"pass_to_role", "screen_for", "handoff_to"}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", re.sub(r"\(\s*\d+\s*/\s*\d+\s*\)", "", text).lower())


def drawn_actions(d: Diagram) -> Counter:
    out: Counter = Counter()
    for m in d.marks:
        kind = KIND_TO_ACTION[m.kind]
        out[(kind, m.actor, m.target if kind in TARGETED else None)] += 1
    return out


def yaml_actions(frame: dict) -> Counter:
    out: Counter = Counter()
    for a in frame.get("actions") or []:
        kind = a["type"]
        out[(kind, a["actor_role"], a.get("target_role") if kind in TARGETED else None)] += 1
    return out


def compare_play(play: dict, diagrams: list[Diagram]) -> dict | None:
    """Score one play, or return None when its frames can't be paired up."""
    same = [d for d in diagrams if slug(d.title) == slug(play["name"])]
    if not same and len({slug(d.title) for d in diagrams}) == 1:
        same = diagrams    # only one play on the page, so a reworded name is fine
    if not same or len(same) != len(play["frames"]):
        return None
    errors, hits, drawn_n, yaml_n = [], 0, 0, 0
    for d, frame in zip(same, play["frames"]):
        for p in frame["players"]:
            if p["role"] in d.players:
                errors.append(dist(d.players[p["role"]], (p["x"], p["y"])))
        drawn, got = drawn_actions(d), yaml_actions(frame)
        hits += sum((drawn & got).values())
        drawn_n += sum(drawn.values())
        yaml_n += sum(got.values())
    return {
        "id": play["id"], "season": play["season"], "page": play["source_page"],
        "errors_ft": errors, "hits": hits, "drawn": drawn_n, "recorded": yaml_n,
    }


def audit(plays_dir: pathlib.Path) -> tuple[list[dict], list[str]]:
    import pypdfium2 as pdfium

    docs = {s: pdfium.PdfDocument(str(p)) for s, p in BOOKS.items() if p.exists()}
    scored, unmatched = [], []
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    for path in sorted(plays_dir.rglob("*.yaml")):
        if path.name.startswith("_"):
            continue
        play = yaml.load(path.read_text(encoding="utf-8"), Loader=loader)
        doc = docs.get(play["season"])
        page = play.get("source_page")
        if doc is None or not page:
            unmatched.append(play["id"])
            continue
        result = compare_play(play, parse_page(doc[page - 1]))
        if result:
            scored.append(result)
        else:
            unmatched.append(play["id"])
    for doc in docs.values():
        doc.close()
    return scored, unmatched


def summarise(rows: list[dict]) -> dict:
    errors = sorted(e for r in rows for e in r["errors_ft"])
    hits, drawn, recorded = (sum(r[k] for r in rows) for k in ("hits", "drawn", "recorded"))
    perfect = sum(1 for r in rows if r["hits"] == r["drawn"] == r["recorded"])
    return {
        "plays": len(rows),
        "median_error_ft": round(statistics.median(errors), 1),
        "p90_error_ft": round(errors[int(len(errors) * 0.9)], 1),
        "within_3ft_pct": round(100 * sum(e <= 3 for e in errors) / len(errors)),
        "drawn_actions_found_pct": round(100 * hits / drawn) if drawn else None,
        "recorded_actions_correct_pct": round(100 * hits / recorded) if recorded else None,
        "plays_with_every_action_right_pct": round(100 * perfect / len(rows)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score play YAMLs against exact PDF geometry")
    ap.add_argument("--plays-dir", type=pathlib.Path, default=ROOT / "plays")
    ap.add_argument("--worst", type=int, default=0, help="also list the N plays with the largest position error")
    args = ap.parse_args()

    scored, unmatched = audit(args.plays_dir)
    by_season = defaultdict(list)
    for r in scored:
        by_season[r["season"]].append(r)
    for season, rows in sorted(by_season.items()):
        print(season, json.dumps(summarise(rows), indent=1))
    print(f"unmatched plays (frame count or title differs from the PDF): {len(unmatched)}")
    if args.worst:
        rows = sorted(scored, key=lambda r: -statistics.mean(r["errors_ft"]))[: args.worst]
        for r in rows:
            print(f"  {statistics.mean(r['errors_ft']):5.1f} ft  {r['hits']}/{r['drawn']} actions  p{r['page']}  {r['id']}")


if __name__ == "__main__":
    main()
