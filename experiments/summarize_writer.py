"""Print the study 2 tables from results/binding and results/writer.

    python experiments/summarize_writer.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
COUNTS = ("2", "4", "8", "12", "16", "24")


def load(folder):
    return [json.loads(f.read_text()) for f in sorted((ROOT / folder).glob("*.json"))]


def pct(x):
    return f"{100 * x:.1f}"


def main():
    print("Binding probe: key accuracy (%) by number of records\n")
    print("| Row | Seed | " + " | ".join(COUNTS) + " |")
    print("| --- | ---: |" + " ---: |" * len(COUNTS))
    for d in load("binding"):
        print(f"| `{d['row']}` | {d['seed']} | " + " | ".join(pct(d["acc"][n]) for n in COUNTS) + " |")
    for folder, title in (("writer", "End to end"), ("writer/curriculum", "With curriculum")):
        print(f"\n{title}: answer accuracy (%)\n")
        print("| Row | Seed | 8 records | 12 records | int8 | int4 |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        chains = []
        for d in load(folder):
            if "acc1" in d["final"]:
                chains.append(d)
                continue
            cells = [pct(d[k]["acc"]) if k in d else "" for k in
                     ("final", "more_records", "int8", "int4")]
            print(f"| `{d['row']}` | {d['seed']} | " + " | ".join(cells) + " |")
        if chains:
            print("\n| Row | Seed | One-step | Two-step |\n| --- | ---: | ---: | ---: |")
        for d in chains:
            print(f"| `{d['row']}` | {d['seed']} | {pct(d['final']['acc1'])} | {pct(d['final']['acc2'])} |")


if __name__ == "__main__":
    main()
