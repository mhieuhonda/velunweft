"""Checks on the study implementation. Run with `python -m pytest -q`."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from velunweft import tasks
from velunweft.model import (Config, block_scores, delta_memory, forward, init, rms, rope,
                             writer)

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


def recurrent_memory(p, cfg, x):
    """Independent reference for delta_memory: one step at a time."""
    B, T = x.shape[:2]
    H, dh = cfg.heads, cfg.d_head
    y = np.asarray(rms(x, p["n"]))
    split = lambda w: (y @ np.asarray(w)).reshape(B, T, H, dh)
    unit = lambda z: z / np.sqrt((z * z).sum(-1, keepdims=True) + 1e-6)
    q, k, v = unit(split(p["q"])), unit(split(p["k"])), split(p["v"])
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    keep = sig(y @ np.asarray(p["keep"]) + np.asarray(p["keep_b"]))
    write = sig(y @ np.asarray(p["write"]) + np.asarray(p["write_b"]))
    S = np.zeros((B, H, dh, dh), np.float32)
    out = np.zeros((B, T, H, dh), np.float32)
    for t in range(T):
        old = np.einsum("bhij,bhj->bhi", S, k[:, t])
        S = S - write[:, t, :, None, None] * old[..., None] * k[:, t, :, None, :]
        S = keep[:, t, :, None, None] * S + (write[:, t, :, None] * v[:, t])[..., None] * k[:, t, :, None, :]
        out[:, t] = np.einsum("bhij,bhj->bhi", S, q[:, t])
    out = out / np.sqrt((out * out).mean(-1, keepdims=True) + 1e-5)
    return (out.reshape(B, T, H * dh) * np.asarray(p["gain"])) @ np.asarray(p["o"]), S


MEM = replace(BASE, memory=True)


def test_parallel_memory_matches_the_recurrence():
    params, tok, *_ = make(MEM)
    x = params["emb"][tok]
    out, state = delta_memory(params["mem"], MEM, x)
    want, want_state = recurrent_memory(params["mem"], MEM, x)
    np.testing.assert_allclose(out, want, atol=1e-4)
    np.testing.assert_allclose(state, want_state, atol=1e-4)


def test_memory_can_be_streamed_from_a_fixed_size_state():
    params, tok, *_ = make(MEM)
    x = params["emb"][tok]
    full, _ = delta_memory(params["mem"], MEM, x)
    state, parts = None, []
    for lo, hi in ((0, 7), (7, 8), (8, x.shape[1])):
        out, state = delta_memory(params["mem"], MEM, x[:, lo:hi], state)
        parts.append(out)
        assert state.shape == (x.shape[0], MEM.heads, MEM.d_head, MEM.d_head)
    np.testing.assert_allclose(jnp.concatenate(parts, 1), full, atol=1e-4)


def test_memory_writer_is_causal_and_reaches_past_the_window():
    params, tok, *_ = make(MEM)
    other = tok.at[:, 3].set((tok[:, 3] + 1) % 90)
    a, b = writer(params, MEM, tok)[0], writer(params, MEM, other)[0]
    np.testing.assert_allclose(a[:, :3], b[:, :3], atol=1e-5)
    beyond = 3 + MEM.stem_layers * (MEM.window - 1) + 1
    assert np.abs(np.asarray(a[:, beyond:] - b[:, beyond:])).max() > 1e-6


def test_enabling_memory_keeps_the_other_weights():
    a = init(jax.random.PRNGKey(3), BASE)
    b = init(jax.random.PRNGKey(3), MEM)
    b.pop("mem")
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_array_equal(x, y)


def test_split_task_answers_go_through_the_tag():
    tok, ans, _, gold, tag = tasks.split_batch(np.random.default_rng(5), 300)
    for row, a, g, t in zip(tok, ans, gold, tag):
        first = {int(row[i]): int(row[i + 1]) for i in range(0, 16, 2)}
        second = {int(row[i]): int(row[i + 1]) for i in range(22, 38, 2)}
        assert first[int(row[-1])] == t and second[t] == a
        assert row[4 * g[0]:4 * g[0] + 4].tolist().count(int(row[-1])) == 1
        assert int(t) in row[4 * g[1]:4 * g[1] + 4]
        assert (row[16:22] == tasks.FILLER).all()


def test_bank_token_path_leaves_the_writer_state_alone():
    cfg = replace(MEM, bank_token=True)
    params, tok, *_ = make(cfg)
    plain = {k: v for k, v in params.items() if k != "bank_t"}
    a, b = writer(params, cfg, tok), writer(plain, MEM, tok)
    for i in (0, 1, 2):
        np.testing.assert_array_equal(a[i], b[i])
    assert np.abs(np.asarray(a[3] - b[3])).max() > 1e-3
