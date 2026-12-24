"""Study 2b: which writers can bind a split fact at all?

    python experiments/binding.py --seconds 280     # rerun until "all done"

The writer alone is trained, with a label at every second-half value position:
predict the key that shares its tag. There is no reader. This separates what a
writer can compute from what answer-only training manages to find. Records use
the split layout of `tasks.split_batch`; accuracy is measured as the number of
records grows. JSON goes to results/binding/.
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

import jax                                    # noqa: E402
import jax.numpy as jnp                       # noqa: E402
import numpy as np                            # noqa: E402
import optax                                  # noqa: E402

from velunweft import tasks                   # noqa: E402
from velunweft.model import Config, init, rms, writer  # noqa: E402
from velunweft.train import optimizer         # noqa: E402

BASE = dict(vocab=99, d=48, d_head=12, d_ff=96, stem_layers=2, window=4)
ROWS = {
    "window": dict(),
    "window_memory": dict(memory=True),
    "window_memory_half": dict(memory=True, mem_heads=2),
    "window_memory_double": dict(memory=True, mem_heads=8),
    "window_memory_wide": dict(memory=True, mem_dim=24),
    "full": dict(window=0),
    # `_flat` rows train on eight records from the start instead of 2, 4, then 8.
    "full_flat": dict(window=0),
    "window_memory_double_flat": dict(memory=True, mem_heads=8),
}
GAP, POOL, GROW = 6, tasks.N_SYM, 750


def batch(rng, size, n_rec):
    """Tokens, the positions of the second-half values, and the key each one needs."""
    tok = tasks.split_batch(rng, size, n_rec=n_rec, gap=GAP, n_sym_pool=POOL)[0]
    first = tok[:, :2 * n_rec]
    at = 2 * n_rec + GAP + 1 + 2 * np.arange(n_rec)
    tags = tok[:, at - 1]
    match = tags[:, :, None] == first[:, None, 1::2]
    keys = np.take_along_axis(first[:, 0::2], match.argmax(-1), 1)
    return tok, at, keys.astype(np.int32)


def logits_at(params, cfg, tok, at):
    h = writer(params, cfg, tok)[0]
    return rms(h[:, at], params["n_out"]) @ params["emb"].T


def evaluate(params, cfg, n_rec, size=2000, seed=30_000):
    fn = jax.jit(lambda p, t, a: logits_at(p, cfg, t, a).argmax(-1))
    tok, at, keys = batch(np.random.default_rng(seed + n_rec), size, n_rec)
    got = np.concatenate([np.asarray(fn(params, tok[i:i + 250], at)) for i in range(0, size, 250)])
    return float((got == keys).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=280)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--rows", nargs="*", default=list(ROWS))
    args = ap.parse_args()
    out, ck = ROOT / "results" / "binding", ROOT / ".ckpt"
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
            cfg = Config(**{**BASE, **ROWS[name]})
            opt = optimizer(args.steps)

            def loss_fn(p, tok, at, keys):
                return optax.softmax_cross_entropy_with_integer_labels(
                    logits_at(p, cfg, tok, at), keys).mean()

            @jax.jit
            def step(p, s, tok, at, keys):
                ce, g = jax.value_and_grad(loss_fn)(p, tok, at, keys)
                up, s = opt.update(g, s, p)
                return optax.apply_updates(p, up), s, ce

            saved = ck / f"binding-{name}-s{seed}.pkl"
            if saved.exists():
                (params, state), data, it, history = pickle.loads(saved.read_bytes())
            else:
                params = init(jax.random.PRNGKey(seed), cfg)
                state, data, it, history = opt.init(params), np.random.default_rng(seed), 0, []
            while it < args.steps:
                flat = name.endswith("_flat")
                n_rec = 8 if flat or it >= 2 * GROW else (2 if it < GROW else 4)
                params, state, ce = step(params, state, *batch(data, 64, n_rec))
                it += 1
                if it % 1000 == 0:
                    history.append(dict(step=it, loss=float(ce), acc8=evaluate(params, cfg, 8, 500)))
                if it % 100 == 0 and it < args.steps:
                    late = time.time() > deadline
                    if late or it % 500 == 0:
                        saved.write_bytes(pickle.dumps(
                            (jax.device_get((params, state)), data, it, history)))
                    if late:
                        print(f"paused {name} seed {seed} at step {it}", flush=True)
                        return
            result = dict(row=name, seed=seed, steps=args.steps, config=asdict(cfg), history=history,
                          acc={n: evaluate(params, cfg, n) for n in (2, 4, 8, 12, 16, 24)})
            dest.write_text(json.dumps(result, indent=1))
            saved.unlink(missing_ok=True)
            print(name, seed, {k: round(v, 3) for k, v in result["acc"].items()}, flush=True)
    print("all done")


if __name__ == "__main__":
    main()
