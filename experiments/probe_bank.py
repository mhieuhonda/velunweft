"""What does the bank hold at the positions a split-fact reader has to find?

    python experiments/probe_bank.py split/memory_r1_bind_skip --seed 0

Needs the weights that writer.py leaves in .ckpt/. Fits a ridge probe from the
final writer state and from the bank value and key to the token itself and to
the key that shares its tag, and reruns the reader with full and oracle reads.
"""

import argparse
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402

from velunweft import tasks                           # noqa: E402
from velunweft.model import Config, forward, writer   # noqa: E402

N, VOCAB = 8, 99


def ridge(x, label, n_fit):
    x = np.c_[x, np.ones(len(x))]
    w = np.linalg.solve(x[:n_fit].T @ x[:n_fit] + 1e-2 * np.eye(x.shape[1]),
                        x[:n_fit].T @ np.eye(VOCAB)[label[:n_fit]])
    return float(((x[n_fit:] @ w).argmax(-1) == label[n_fit:]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("row")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stem = f"{args.row.replace('/', '_')}-s{args.seed}"
    cfg = Config(**json.loads((ROOT / "results" / "writer" / f"{stem}.json").read_text())["config"])
    params = pickle.loads((ROOT / ".ckpt" / f"{stem}.params").read_bytes())

    tok, ans, _, gold, _ = tasks.split_batch(np.random.default_rng(1), 1000, n_sym_pool=40)
    at = 4 * N + 6 - 2 * N + 1 + 2 * np.arange(N)          # second-half value positions
    pairs = [dict(zip(r[1:2 * N:2], r[0:2 * N:2])) for r in tok]
    keys = np.array([[d[r[a - 1]] for a in at] for d, r in zip(pairs, tok)]).reshape(-1)
    values = tok[:, at].reshape(-1)
    h, _, k, v = writer(params, cfg, tok)
    report = {}
    for name, z in (("state", h), ("bank value", v), ("bank key", k)):
        x = np.asarray(z)[:, at].reshape(len(values), -1)
        report[f"value from {name}"] = ridge(x, values, 6000)
        report[f"key from {name}"] = ridge(x, keys, 6000)
    second = np.stack([gold[:, 1], gold[:, 1]], 1)
    for read in ("packet", "full", "oracle"):
        logits = forward(params, replace(cfg, read=read), tok, gold=second)[0]
        report[f"reader accuracy, {read} read"] = float((np.asarray(logits).argmax(-1) == ans).mean())
    out = ROOT / "results" / "probe"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(report, indent=1))
    for key, val in report.items():
        print(f"{key:32s} {100 * val:5.1f}")


if __name__ == "__main__":
    main()
