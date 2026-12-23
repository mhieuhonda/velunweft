"""Checks on the study implementation. Run with `python -m pytest -q`."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from velunweft import tasks
from velunweft.model import Config, block_scores, forward, init, rms, rope, writer

BASE = Config(d=48, d_head=12, d_ff=96, stem_layers=2, window=4)


def make(cfg, seed=0, size=6, n_rec=15):
    params = init(jax.random.PRNGKey(seed), cfg)
    tok, ans, hop, gold, _ = tasks.batch(np.random.default_rng(seed), size, n_rec=n_rec,
                                      block=cfg.block)
    return params, jnp.asarray(tok), ans, hop, jnp.asarray(gold)


def test_task_answers_follow_the_records():
    tok, ans, hop, gold, bridge = tasks.batch(np.random.default_rng(3), 400)
    for row, a, h, g, b in zip(tok, ans, hop, gold, bridge):
        recs = {int(row[i]): (int(row[i + 1]), (i + 1) // 4) for i in range(0, len(row) - 2, 2)}
        key = int(row[-1])
        assert recs[key][0] == b
        for step in range(h):
            key, blk = recs[key]
            assert blk == g[step]
        assert key == a
        assert row[-2] == (tasks.FLAG_1 if h == 1 else tasks.FLAG_2)


@pytest.mark.parametrize("window", [0, 4])
def test_writer_is_causal(window):
    cfg = replace(BASE, window=window)
    params, tok, *_ = make(cfg)
    other = tok.at[:, 20:].set((tok[:, 20:] + 7) % 90)
    for a, b in zip(writer(params, cfg, tok), writer(params, cfg, other)):
        np.testing.assert_allclose(a[:, :20], b[:, :20], atol=1e-5)


def test_window_writer_has_bounded_receptive_field():
    """A token can influence at most layers * (window - 1) later positions."""
    params, tok, *_ = make(BASE)
    other = tok.at[:, 3].set((tok[:, 3] + 1) % 90)
    reach = BASE.stem_layers * (BASE.window - 1)
    for a, b in zip(writer(params, BASE, tok), writer(params, BASE, other)):
        np.testing.assert_allclose(a[:, 3 + reach + 1:], b[:, 3 + reach + 1:], atol=1e-5)
        assert np.abs(np.asarray(a[:, 3] - b[:, 3])).max() > 1e-4


def test_selecting_every_remote_block_equals_full_read():
    params, tok, *_ = make(BASE)
    nb = tok.shape[1] // BASE.block
    full = forward(params, replace(BASE, read="full"), tok)[0]
    for reselect in (False, True):
        cfg = replace(BASE, k=nb - 1 - BASE.local_blocks, reselect=reselect)
        np.testing.assert_allclose(forward(params, cfg, tok)[0], full, atol=1e-4)


def gathered(params, cfg, tok):
    """Independent reference: copy the packet out, then attend to the copy."""
    B, T = tok.shape
    H, dh, S = cfg.heads, cfg.d_head, cfg.block
    nb = T // S
    h, y, k_pre, v = writer(params, cfg, tok)
    k = rope(k_pre, jnp.arange(T)[None, :, None])
    idx_k = y @ params["idx_k"]
    p = params["reader"][0]
    u = h[:, -1]
    ids = None
    for r in range(cfg.rounds):
        q_pre = (rms(u, p["n1"]) @ p["q"]).reshape(B, H, dh)
        q = rope(q_pre, jnp.full((B, 1), T - 1))
        if r == 0 or cfg.reselect:
            s = np.array(block_scores(params, cfg, u, q_pre, k_pre, idx_k))
            s[:, nb - 1 - cfg.local_blocks:] = -np.inf
            top = np.sort(np.argsort(-s, axis=1, kind="stable")[:, :cfg.k], axis=1)
            local = np.arange((nb - 1 - cfg.local_blocks) * S, T)
            ids = np.stack([np.concatenate([(row[:, None] * S + np.arange(S)).ravel(), local])
                            for row in top])
        kk = jnp.take_along_axis(k, jnp.asarray(ids)[:, :, None, None], 1)
        vv = jnp.take_along_axis(v, jnp.asarray(ids)[:, :, None, None], 1)
        a = jax.nn.softmax(jnp.einsum("bhd,bshd->bhs", q, kk) / dh ** 0.5, -1)
        u = u + jnp.einsum("bhs,bshd->bhd", a, vv).reshape(B, H * dh) @ p["o"]
        z = rms(u, p["n2"])
        u = u + (jax.nn.silu(z @ p["w1"]) * (z @ p["w2"])) @ p["w3"]
    return rms(u, params["n_out"]) @ params["emb"].T


@pytest.mark.parametrize("index", ["mean", "token"])
@pytest.mark.parametrize("reselect", [False, True])
def test_masked_packet_matches_gathered_packet(index, reselect):
    cfg = replace(BASE, index=index, reselect=reselect, k=2)
    params, tok, *_ = make(cfg)
    np.testing.assert_allclose(forward(params, cfg, tok)[0], gathered(params, cfg, tok), atol=1e-4)


def test_zero_rounds_is_the_writer_head():
    params, tok, *_ = make(BASE)
    h = writer(params, BASE, tok)[0]
    want = rms(h[:, -1], params["n_out"]) @ params["emb"].T
    np.testing.assert_allclose(forward(params, BASE, tok, rounds=0)[0], want, atol=1e-6)


@pytest.mark.parametrize("change", [dict(st_bias=1.0), dict(distill=1.0)])
def test_training_signals_leave_the_forward_pass_alone(change):
    cfg = replace(BASE, reselect=True)
    params, tok, *_ = make(cfg)
    rng = jax.random.PRNGKey(1)
    np.testing.assert_allclose(forward(params, replace(cfg, **change), tok, rng=rng)[0],
                               forward(params, cfg, tok, rng=rng)[0], atol=1e-6)


def test_exploration_is_training_only():
    cfg = replace(BASE, explore=1, k=2)
    params, tok, *_ = make(cfg)
    assert int(forward(params, cfg, tok)[1][0, 0].sum()) == 2
    assert int(forward(params, cfg, tok, rng=jax.random.PRNGKey(0))[1][0, 0].sum()) == 3


def test_block_bias_gradient_identity():
    """d y / d s_B = P_B (mean_B - y) for attention with a per-block logit bias."""
    rng = np.random.default_rng(0)
    z = jnp.asarray(rng.normal(size=20))
    v = jnp.asarray(rng.normal(size=(20, 3)))
    blk = np.repeat(np.arange(5), 4)
    read = lambda s: jax.nn.softmax(z + s[blk]) @ v
    jac = jax.jacobian(read)(jnp.zeros(5))           # (3, 5)
    p = jax.nn.softmax(z)
    y = p @ v
    for b in range(5):
        m = p[blk == b].sum()
        mean = p[blk == b] @ v[blk == b] / m
        np.testing.assert_allclose(jac[:, b], m * (mean - y), atol=1e-6)


def test_centred_block_bias_leaves_the_forward_pass_alone():
    cfg = replace(BASE, reselect=True, explore=1)
    params, tok, *_ = make(cfg)
    rng = jax.random.PRNGKey(1)
    biased = replace(cfg, st_bias=1.0, st_center=True)
    np.testing.assert_allclose(forward(params, biased, tok, rng=rng)[0],
                               forward(params, cfg, tok, rng=rng)[0], atol=1e-6)
