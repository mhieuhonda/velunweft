"""Study 2: what the writer and the reader each have to do.

    python experiments/writer.py --seconds 280     # rerun until "all done"

`split/*` rows use the split-fact task, where a key and its value are far apart
and share only a tag. `chain/*` rows rerun the two-step lookup of study 1
without the intermediate label. One JSON file per (row, seed) goes to
results/writer/. Unfinished runs resume from .ckpt/.
"""

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_enable_fast_math=true")

import jax                                    # noqa: E402
import jax.numpy as jnp                       # noqa: E402
import numpy as np                            # noqa: E402
import optax                                  # noqa: E402

from velunweft import tasks                   # noqa: E402
from velunweft.model import Config, forward, rms, rope, writer  # noqa: E402
from velunweft.train import Trainer, N_REC, POOL, evaluate  # noqa: E402

BASE = dict(d=48, d_head=12, d_ff=96, window=4, stem_layers=2, k=1, block=4,
            round_emb=True, reselect=True, index="token", distill=1.0)
WARM = 2000
SPLIT_WARM, STEPS = 1500, {"split": 4000, "adjacent": 4000, "chain": 6000}
SPLIT = dict(vocab=99)
GAP = 6                 # filler between the halves; the default of split_batch

# name: (task, config changes, full-read warm-up steps, curriculum)
# For chain rows the curriculum is the number of one-hop-only steps. Split rows train
# on eight records from the start; `--grow` trains them on 2, then 4, then 8 records
# instead, which made every row worse (results/writer/curriculum/).
GROW = 750
ROWS = {
    # A writer that sees everything: the fact is bound before the reader starts.
    "split/full_writer_r1":    ("split", dict(SPLIT, window=0, rounds=1), SPLIT_WARM, 0),
    # Window writer. One read cannot connect the two halves; two reads can.
    "split/window_r1":         ("split", dict(SPLIT, rounds=1), SPLIT_WARM, 0),
    "split/window_r2":         ("split", dict(SPLIT, rounds=2), SPLIT_WARM, 0),
    "split/window_r2_tag":     ("split", dict(SPLIT, rounds=2, bridge=1.0), SPLIT_WARM, 0),
    # Window writer with a fixed-size delta-rule memory.
    "split/memory_r1":         ("split", dict(SPLIT, rounds=1, memory=True), SPLIT_WARM, 0),
    "split/memory_r2":         ("split", dict(SPLIT, rounds=2, memory=True), SPLIT_WARM, 0),
    # The same readers with a write-time binding label as a second loss. It has its own
    # linear head. The `_tied` rows reuse the output head instead, and lose the value.
    "split/window_r1_bind":    ("split", dict(SPLIT, rounds=1), SPLIT_WARM, 0),
    "split/memory_r1_bind":    ("split", dict(SPLIT, rounds=1, memory=True, mem_heads=8),
                                SPLIT_WARM, 0),
    "split/memory_r1_bind_tied": ("split", dict(SPLIT, rounds=1, memory=True, mem_heads=8),
                                SPLIT_WARM, 0),
    # The same two rows with a direct path from the token to the bank value.
    "split/window_r1_bind_skip": ("split", dict(SPLIT, rounds=1, bank_token=True),
                                  SPLIT_WARM, 0),
    "split/memory_r1_bind_skip": ("split", dict(SPLIT, rounds=1, memory=True, mem_heads=8,
                                                bank_token=True), SPLIT_WARM, 0),
    # A label on where the reader has to look: attention at the query must go to the
    # value position that answers it. `bind` adds the writer label as well.
    "split/memory_r1_match":   ("split", dict(SPLIT, rounds=1, memory=True, mem_heads=8,
                                              bank_token=True), SPLIT_WARM, 0),
    "split/memory_r1_bind_match": ("split", dict(SPLIT, rounds=1, memory=True, mem_heads=8,
                                                 bank_token=True), SPLIT_WARM, 0),
    "split/window_r1_bind_match": ("split", dict(SPLIT, rounds=1, bank_token=True),
                                   SPLIT_WARM, 0),
    "split/full_writer_r1_bind_match": ("split", dict(SPLIT, window=0, rounds=1, bank_token=True),
                                        SPLIT_WARM, 0),
    # The full-attention row again with 10,000 steps.
    "split/full_writer_r1_bind_match_long": ("split", dict(SPLIT, window=0, rounds=1,
                                                           bank_token=True), SPLIT_WARM, 0),
    "split/memory_r1_staged_tied": ("split", dict(SPLIT, rounds=1, memory=True, mem_heads=8),
                                SPLIT_WARM, 0),
    # Control: one lookup, key next to value, one read, final answer only.
    "adjacent/window_r1":      ("adjacent", dict(rounds=1), SPLIT_WARM, 0),
    # Two-step lookup, final answer only.
    "chain/no_label":          ("chain", dict(rounds=2, stem_layers=1), WARM, 0),
    "chain/no_label_long_warm": ("chain", dict(rounds=2, stem_layers=1), 4000, 0),
    "chain/one_hop_first":     ("chain", dict(rounds=2, stem_layers=1), WARM, 2000),
    "chain/shared_step":       ("chain", dict(rounds=2, stem_layers=1, round_emb=False), WARM, 2000),
}


# rows that start from another row's final weights (same seed)
INIT = {"split/memory_r1_staged_tied": "split/memory_r1_bind_tied"}
BOUND = {"split/window_r1_bind", "split/memory_r1_bind", "split/window_r1_bind_skip",
         "split/memory_r1_bind_match", "split/window_r1_bind_match",
         "split/full_writer_r1_bind_match", "split/full_writer_r1_bind_match_long",
         "split/memory_r1_bind_skip", *INIT, *INIT.values()}


def sampler(task, cfg, curriculum):
    if task == "split":
        def split(rng, size, it):
            n_rec = 8 if not curriculum or it >= 2 * curriculum else (2 if it < curriculum else 4)
            return tasks.split_batch(rng, size, n_rec=n_rec, block=cfg.block, n_sym_pool=POOL)
        return split

    if task == "adjacent":
        return lambda rng, size, it: tasks.batch(rng, size, n_rec=N_REC, block=cfg.block,
                                                 n_sym_pool=POOL, hops=1)

    def chain(rng, size, it):
        return tasks.batch(rng, size, n_rec=N_REC, block=cfg.block, n_sym_pool=POOL,
                           hops=1 if it < curriculum else None)
    return chain


def binding_loss(cfg, tied):
    """At every second-half value position, predict the key that shares its tag."""
    def loss(params, tok):
        n_rec = (tok.shape[1] - GAP - 2) // 4
        first = tok[:, :2 * n_rec]
        at = 2 * n_rec + GAP + 1 + 2 * jnp.arange(n_rec)
        match = tok[:, at - 1][:, :, None] == first[:, None, 1::2]
        keys = jnp.take_along_axis(first[:, 0::2], match.argmax(-1), 1)
        h = writer(params, cfg, tok)[0][:, at]
        head = params["emb"].T if tied else params["bind_head"]
        logits = rms(h, params["n_out"]) @ head
        return optax.softmax_cross_entropy_with_integer_labels(logits, keys).mean()
    return loss


def match_loss(cfg):
    """Read attention at the query should fall on the value that answers it."""
    def loss(params, tok):
        B, T = tok.shape
        n_rec = (T - GAP - 2) // 4
        row = jnp.arange(B)
        first = tok[:, :2 * n_rec]
        mine = jnp.argmax(first[:, 0::2] == tok[:, -1:], -1)
        tag = first[:, 1::2][row, mine]
        at = 2 * n_rec + GAP + 1 + 2 * jnp.arange(n_rec)
        target = at[jnp.argmax(tok[:, at - 1] == tag[:, None], -1)]
        h, _, k_pre, _ = writer(params, cfg, tok)
        u = h[:, -1] + (params["round"][0] if cfg.round_emb else 0.0)
        p = params["reader"][0]
        q = (rms(u, p["n1"]) @ p["q"]).reshape(B, cfg.heads, cfg.d_head)
        q = rope(q, jnp.full((B, 1), T - 1))
        k = rope(k_pre, jnp.arange(T)[None, :, None])
        a = jax.nn.softmax(jnp.einsum("bhd,bshd->bhs", q, k) / cfg.d_head ** 0.5, -1)
        return -jnp.mean(jnp.log(a.mean(1)[row, target] + 1e-9))
    return loss


def extra_loss(name, cfg):
    terms = []
    if name in BOUND:
        terms.append(binding_loss(cfg, name.endswith("_tied")))
    if "_match" in name:
        terms.append(match_loss(cfg))
    if not terms:
        return None
    return lambda params, tok: sum(term(params, tok) for term in terms)


def split_eval(params, cfg, n_rec=8, size=4000, seed=10_001):
    """Accuracy on held-out split facts, and how often each half was fetched."""
    fn = jax.jit(lambda p, t, g: forward(p, cfg, t, gold=g)[:2])
    tok, ans, _, gold, _ = tasks.split_batch(np.random.default_rng(seed), size, n_rec=n_rec,
                                             block=cfg.block, n_sym_pool=POOL)
    far = tok.shape[1] // cfg.block - 1 - cfg.local_blocks
    hit, got, n = 0, [0, 0], [0, 0]
    for i in range(0, size, 500):
        g = gold[i:i + 500]
        logits, sel = fn(params, jnp.asarray(tok[i:i + 500]), jnp.asarray(g))
        hit += int((np.asarray(logits).argmax(-1) == ans[i:i + 500]).sum())
        if sel is None or cfg.read == "full":
            continue
        sel = np.asarray(sel)
        for half, r in ((0, 0), (1, sel.shape[1] - 1)):
            m = g[:, half] < far
            got[half] += int(sel[np.arange(len(g)), r, g[:, half]][m].sum())
            n[half] += int(m.sum())
    out = dict(acc=hit / size)
    if cfg.read != "full":
        out["first_read_tag_half"] = got[0] / max(n[0], 1)
        out["last_read_value_half"] = got[1] / max(n[1], 1)
    return out


def one_hop_eval(params, cfg, size=4000, seed=10_001):
    """Accuracy on held-out single lookups with adjacent key and value."""
    fn = jax.jit(lambda p, t: forward(p, cfg, t)[0])
    tok, ans = tasks.batch(np.random.default_rng(seed), size, n_rec=N_REC, block=cfg.block,
                           n_sym_pool=POOL, hops=1)[:2]
    hit = sum(int((np.asarray(fn(params, jnp.asarray(tok[i:i + 500]))).argmax(-1)
                   == ans[i:i + 500]).sum()) for i in range(0, size, 500))
    return dict(acc=hit / size)


def final_numbers(task, params, cfg):
    if task == "adjacent":
        return dict(final=one_hop_eval(params, cfg))
    if task == "split":
        return dict(final=split_eval(params, cfg),
                    more_records=split_eval(params, cfg, n_rec=12),
                    int8=split_eval(params, replace(cfg, bank_bits=8, index_bits=8)),
                    int4=split_eval(params, replace(cfg, bank_bits=4, index_bits=4)))
    return dict(final=evaluate(params, cfg), longer=evaluate(params, cfg, n_rec=25),
                int8=evaluate(params, replace(cfg, bank_bits=8, index_bits=8)),
                int4=evaluate(params, replace(cfg, bank_bits=4, index_bits=4)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=280)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=None, help="override the per-task step count")
    ap.add_argument("--rows", nargs="*", default=list(ROWS))
    ap.add_argument("--grow", action="store_true", help="split rows: 2, 4, then 8 records")
    args = ap.parse_args()
    out, ck = ROOT / "results" / "writer", ROOT / ".ckpt"
    if args.grow:
        out, ck = out / "curriculum", ck / "curriculum"
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.seconds
    for seed in range(args.seeds):
        for name in args.rows:
            stem = f"{name.replace('/', '_')}-s{seed}"
            dest = out / f"{stem}.json"
            if dest.exists():
                continue
            if time.time() > deadline - 30:
                return
            task, change, warm, curriculum = ROWS[name]
            if args.grow and task == "split" and name not in INIT:
                curriculum = GROW
            cfg = Config(**{**BASE, **change})
            probe = None
            if task == "split":
                probe = lambda p: split_eval(p, cfg, size=1000, seed=20_001)
            if task == "adjacent":
                probe = lambda p: one_hop_eval(p, cfg, size=1000, seed=20_001)
            steps = args.steps or (10_000 if name.endswith("_long") else STEPS[task])
            run = Trainer(cfg, seed=seed, steps=steps, warmup_full=warm,
                          sample=sampler(task, cfg, curriculum), probe=probe,
                          extra=extra_loss(name, cfg))
            if name in BOUND and not name.endswith("_tied"):
                shape = (cfg.d, cfg.vocab)
                head = jax.random.normal(jax.random.PRNGKey(seed + 99), shape) * cfg.d ** -0.5
                run.params["bind_head"] = head
                run.state = run.opt.init(run.params)
            if name in INIT:
                source = ck / f"{INIT[name].replace('/', '_')}-s{seed}.params"
                if not source.exists():
                    raise SystemExit(f"run {INIT[name]} seed {seed} first")
                run.params = pickle.loads(source.read_bytes())
                run.state = run.opt.init(run.params)
            saved = ck / f"{stem}.pkl"
            if saved.exists():
                run.restore(pickle.loads(saved.read_bytes()))
            start = time.time()
            while True:     # checkpoint every minute, so that a killed process loses little
                done = run.advance(min(deadline, time.time() + 60))
                saved.write_bytes(pickle.dumps(run.snapshot()))
                if done:
                    break
                if time.time() >= deadline:
                    print(f"paused {name} seed {seed} at step {run.it}", flush=True)
                    return
            result = dict(row=name, seed=seed, steps=steps, warmup_full=warm,
                          curriculum=curriculum, config=asdict(cfg), history=run.history,
                          **final_numbers(task, run.params, cfg))
            dest.write_text(json.dumps(result, indent=1))
            (ck / f"{stem}.params").write_bytes(pickle.dumps(run.snapshot()[0][0]))
            saved.unlink(missing_ok=True)
            print(name, seed, {k: round(v, 3) for k, v in result["final"].items()},
                  f"{time.time() - start:.0f}s", flush=True)
    print("all done")


if __name__ == "__main__":
    main()
