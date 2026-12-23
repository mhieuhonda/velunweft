"""Print the selector tables from results/selector/*.json.

    python experiments/summarize.py
"""

import json
from collections import defaultdict
from pathlib import Path

from selector import ROWS

RESULTS = Path(__file__).resolve().parents[1] / "results" / "selector"


def span(xs):
    lo, hi = f"{100 * min(xs):.1f}", f"{100 * max(xs):.1f}"
    return lo if lo == hi else f"{lo}–{hi}"


def main():
    runs = defaultdict(list)
    for path in sorted(RESULTS.glob("*.json")):
        d = json.loads(path.read_text())
        runs[d["row"]].append(d)
    keys = [("final", "acc1"), ("final", "acc2"), ("final", "recall2_2"),
            ("longer", "acc1"), ("longer", "acc2")]
    print("| Row | Seeds | One hop | Two hops | Recall, 2nd block | One hop, longer | Two hops, longer |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in ROWS:
        if row not in runs:
            continue
        cells = []
        for part, key in keys:
            xs = [r[part][key] for r in runs[row] if key in r[part]]
            cells.append(span(xs) if xs else "")
        print(f"| `{row}` | {len(runs[row])} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
