"""Training and evaluation for the selector study."""

import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import tasks
from .model import Config, forward, init

N_REC, POOL = 19, 40


def optimizer(steps, lr=0.01, warmup=200):
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, warmup, steps, lr * 0.1)
    return optax.chain(optax.clip_by_global_norm(1.0),
                       optax.contrib.muon(sched, weight_decay=0.01))


def make_step(cfg, opt, extra=None):
    def loss_fn(params, tok, ans, gold, bridge, rng):
        logits, _, aux = forward(params, cfg, tok, gold=gold, rng=rng, bridge=bridge)
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, ans).mean()
        if extra is not None:
            aux = aux + extra(params, tok)
        return ce + aux, ce

    @jax.jit
    def step(params, state, tok, ans, gold, bridge, rng):
        (_, ce), g = jax.value_and_grad(loss_fn, has_aux=True)(params, tok, ans, gold,
                                                               bridge, rng)
        up, state = opt.update(g, state, params)
        return optax.apply_updates(params, up), state, ce

    return step


def evaluate(params, cfg, n_rec=N_REC, n_sym_pool=POOL, size=4000, seed=10_000):
    """Accuracy and gold-block recall on a fixed held-out draw, per hop.

    Recall counts only gold blocks that lie outside the local region, since the
    local ones are read whatever the selector does.
    """
    fn = jax.jit(lambda p, t, g: forward(p, cfg, t, gold=g)[:2])
    out = {}
    for hop in (1, 2):
        rng = np.random.default_rng(seed + hop)
        tok, ans, _, gold, _ = tasks.batch(rng, size, n_rec=n_rec, hops=hop,
                                           block=cfg.block, n_sym_pool=n_sym_pool)
        nb = tok.shape[1] // cfg.block
        hit, rec, rec_n = 0, [0, 0], [0, 0]
        for i in range(0, size, 500):
            t, g = tok[i:i + 500], gold[i:i + 500]
            logits, sel = fn(params, jnp.asarray(t), jnp.asarray(g))
            hit += int((np.asarray(logits).argmax(-1) == ans[i:i + 500]).sum())
            sel = np.asarray(sel)
            for h in range(hop):
                far = g[:, h] < nb - 1 - cfg.local_blocks
                r = min(h, sel.shape[1] - 1)
                rec[h] += int(sel[np.arange(len(g)), r, g[:, h]][far].sum())
                rec_n[h] += int(far.sum())
        out[f"acc{hop}"] = hit / size
        if cfg.read != "full":
            for h in range(hop):
                out[f"recall{hop}_{h + 1}"] = rec[h] / max(rec_n[h], 1)
    return out


class Trainer:
    """Resumable training run. `advance` stops at a wall-clock deadline."""

    def __init__(self, cfg: Config, seed=0, steps=6000, bs=64, warmup_full=0,
                 sample=None, probe=None, extra=None):
        """`sample(rng, size, it)` returns a batch as `tasks.batch` does and
        `probe(params)` returns a dict of held-out numbers. Both default to the
        chain task of study 1. `extra(params, tok)` is added to the loss."""
        self.cfg, self.seed, self.steps, self.bs = cfg, seed, steps, bs
        self.extra = extra
        self.sample = sample or (lambda rng, size, it: tasks.batch(
            rng, size, n_rec=N_REC, block=cfg.block, n_sym_pool=POOL))
        self.probe = probe or (lambda params: evaluate(params, cfg, size=1000, seed=20_000))
        self.warmup_full = warmup_full
        self.opt = optimizer(steps)
        self.params = init(jax.random.PRNGKey(seed), cfg)
        self.state = self.opt.init(self.params)
        self.data = np.random.default_rng(seed)
        self.it, self.history, self.losses = 0, [], []

    def snapshot(self):
        return jax.device_get((self.params, self.state)), self.data, self.it, self.history, self.losses

    def restore(self, snap):
        (self.params, self.state), self.data, self.it, self.history, self.losses = snap

    def advance(self, deadline, log_every=1000):
        step = make_step(self.cfg, self.opt, self.extra)
        dense = None
        if self.it < self.warmup_full:
            dense = make_step(replace(self.cfg, read="full", explore=0, st_bias=0.0), self.opt,
                              self.extra)
        key = jax.random.PRNGKey(self.seed + 1)
        while self.it < self.steps:
            tok, ans, _, gold, bridge = self.sample(self.data, self.bs, self.it)
            fn = dense if self.it < self.warmup_full else step
            self.params, self.state, ce = fn(self.params, self.state, tok, ans, gold, bridge,
                                             jax.random.fold_in(key, self.it))
            self.losses.append(ce)
            self.it += 1
            if self.it % log_every == 0 or self.it == self.steps:
                probe = self.probe(self.params)
                probe.update(step=self.it, loss=float(np.mean([float(c) for c in self.losses])))
                self.history.append(probe)
                self.losses = []
            if self.it % 100 == 0 and time.time() > deadline:
                self.losses = [float(c) for c in self.losses]
                return False
        return True
