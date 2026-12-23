"""Selector study. Rerun the same command until it prints `all done`.

    python experiments/selector.py --seconds 280

One JSON file per (row, seed) goes to results/selector/. A run that hits the
time limit leaves a checkpoint in .ckpt/ and continues on the next call.
"""

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_enable_fast_math=true")

from velunweft.model import Config           # noqa: E402
from velunweft.train import Trainer, evaluate  # noqa: E402

BASE = dict(d=48, d_head=12, d_ff=96, window=4, stem_layers=1, rounds=2, k=1,
            bridge=1.0, round_emb=True)
WARM = 2000

# name: (config changes, warm-up steps with a full read)
ROWS = {
    "full_read":           (dict(read="full"), 0),
    "oracle":              (dict(read="oracle"), 0),
    "mean_fixed":          (dict(), 0),
    "mean_resel":          (dict(reselect=True), 0),
    "mean_resel_explore":  (dict(reselect=True, explore=1), 0),
    "mean_resel_st":       (dict(reselect=True, explore=1, st_bias=1.0), 0),
    "mean_resel_st_center": (dict(reselect=True, explore=1, st_bias=1.0, st_center=True), 0),
    "mean_resel_distill":  (dict(reselect=True, distill=1.0), 0),
    "token_resel_st":      (dict(reselect=True, explore=1, st_bias=1.0, index="token"), 0),
    "warm_mean_fixed":     (dict(), WARM),
    "warm_mean_resel":     (dict(reselect=True), WARM),
    "warm_distill_resel":  (dict(reselect=True, distill=1.0), WARM),
    "warm_token_resel":    (dict(reselect=True, distill=1.0, index="token"), WARM),
    "warm_token_fixed":    (dict(distill=1.0, index="token"), WARM),
    "token_resel_distill": (dict(reselect=True, distill=1.0, index="token"), 0),
    "token_resel_st_center": (dict(reselect=True, explore=1, st_bias=1.0, st_center=True,
                                   index="token"), 0),
    "fullwriter_full_read": (dict(read="full", window=0), 0),
    "fullwriter_mean_fixed": (dict(window=0), 0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=280)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--rows", nargs="*", default=list(ROWS))
    args = ap.parse_args()
    out, ck = ROOT / "results" / "selector", ROOT / ".ckpt"
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(exist_ok=True)
    deadline = time.time() + args.seconds
    for seed in range(args.seeds):
        for name in args.rows:
            dest = out / f"{name}-s{seed}.json"
            if dest.exists():
                continue
            if time.time() > deadline - 20:
                return
            change, warm = ROWS[name]
            cfg = Config(**{**BASE, **change})
            run = Trainer(cfg, seed=seed, steps=args.steps, warmup_full=warm)
            saved = ck / f"{name}-s{seed}.pkl"
            if saved.exists():
                run.restore(pickle.loads(saved.read_bytes()))
            start = time.time()
            if not run.advance(deadline):
                saved.write_bytes(pickle.dumps(run.snapshot()))
                print(f"paused {name} seed {seed} at step {run.it}", flush=True)
                return
            result = dict(row=name, seed=seed, steps=args.steps, warmup_full=warm,
                          config=asdict(cfg), history=run.history,
                          final=evaluate(run.params, cfg),
                          longer=evaluate(run.params, cfg, n_rec=25))
            dest.write_text(json.dumps(result, indent=1))
            (ck / f"{name}-s{seed}.params").write_bytes(pickle.dumps(run.snapshot()[0][0]))
            saved.unlink(missing_ok=True)
            f = result["final"]
            print(name, seed, {k: round(v, 3) for k, v in f.items()},
                  f"{time.time() - start:.0f}s", flush=True)
    print("all done")


if __name__ == "__main__":
    main()
