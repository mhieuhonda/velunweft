"""Causal writer, block selector and tied reader in plain JAX.

This is a study implementation. It predicts only the final position of each
sequence and applies the packet as an attention mask over the whole bank. That
is the same function as gathering the selected entries; it saves no compute.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Config:
    vocab: int = 98
    d: int = 64
    heads: int = 4
    d_head: int = 16
    d_ff: int = 128
    stem_layers: int = 2
    window: int = 0          # 0 = full causal writer; w = sliding window of w
    block: int = 4
    local_blocks: int = 1    # complete blocks kept before the current one
    k: int = 3               # remote blocks
    rounds: int = 2
    read: str = "packet"     # "full", "packet" or "oracle"
    index: str = "mean"      # "mean": pooled pre-RoPE keys; "token": sketch
    d_index: int = 16
    reselect: bool = False   # choose blocks again on every round
    st_bias: float = 0.0     # >0: straight-through block-score bias
    st_center: bool = False  # subtract the mean score of the selected blocks
    explore: int = 0         # extra random remote blocks during training
    distill: float = 0.0     # >0: fit selector scores to full-read block mass
    round_emb: bool = False  # add a learned vector to the state before each round
    untied: bool = False     # separate reader weights per round
    bridge: float = 0.0      # >0: supervise the first exit with the bridge value
    memory: bool = False     # fixed-size gated delta-rule mixer in the last writer layer
    mem_heads: int = 0       # heads of that mixer; 0 = same as `heads`
    bank_token: bool = False # bank V also gets a direct projection of the token itself
    mem_dim: int = 0         # key and value width of each of its heads; 0 = `d_head`
    bank_bits: int = 0       # >0: round bank K/V to this many bits (no gradient)
    index_bits: int = 0      # >0: round index codes to this many bits (no gradient)


def init(key, cfg):
    def mat(k, shape, scale=None):
        scale = scale or shape[0] ** -0.5
        return jax.random.normal(k, shape) * scale

    keys = iter(jax.random.split(key, 200))
    d, a = cfg.d, cfg.heads * cfg.d_head

    def block(with_kv):
        p = {
            "n1": jnp.ones(d), "n2": jnp.ones(d),
            "q": mat(next(keys), (d, a)), "o": mat(next(keys), (a, d), 0.5 * a ** -0.5),
            "w1": mat(next(keys), (d, cfg.d_ff)), "w2": mat(next(keys), (d, cfg.d_ff)),
            "w3": mat(next(keys), (cfg.d_ff, d), 0.5 * cfg.d_ff ** -0.5),
        }
        if with_kv:
            p["k"] = mat(next(keys), (d, a))
            p["v"] = mat(next(keys), (d, a))
        return p

    def delta(k):
        ks = jax.random.split(k, 6)
        heads = cfg.mem_heads or cfg.heads
        a = heads * (cfg.mem_dim or cfg.d_head)
        return {
            "n": jnp.ones(d), "gain": jnp.ones(a),
            "q": mat(ks[0], (d, a)), "k": mat(ks[1], (d, a)), "v": mat(ks[2], (d, a)),
            "o": mat(ks[3], (a, d), 0.5 * a ** -0.5),
            "keep": mat(ks[4], (d, heads)), "write": mat(ks[5], (d, heads)),
            "keep_b": jnp.full(heads, 4.0), "write_b": jnp.zeros(heads),
        }

    params = {
        "emb": mat(next(keys), (cfg.vocab, d), 1.0 * d ** -0.5),
        "stem": [block(True) for _ in range(cfg.stem_layers)],
        "bank_n": jnp.ones(d),
        "bank_k": mat(next(keys), (d, a)),
        "bank_v": mat(next(keys), (d, a)),
        "reader": [block(False) for _ in range(cfg.rounds if cfg.untied else 1)],
        "round": jnp.zeros((cfg.rounds, d)) + 0.1 * jax.random.normal(next(keys), (cfg.rounds, d)),
        "idx_k": mat(next(keys), (d, cfg.d_index)),
        "idx_q": mat(next(keys), (d, cfg.d_index)),
        "n_out": jnp.ones(d),
    }
    if cfg.bank_token:
        params["bank_t"] = mat(jax.random.fold_in(key, 2), (d, a), a ** -0.5)
    if cfg.memory:
        # a separate key stream, so that enabling the memory leaves other weights unchanged
        params["mem"] = delta(jax.random.fold_in(key, 1))
    return params


def rms(x, g):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-5) * g


def rope(x, pos):
    """x: (..., d_head), pos broadcastable to x.shape[:-1]."""
    half = x.shape[-1] // 2
    freq = 10000.0 ** (-jnp.arange(half) / half)
    ang = pos[..., None] * freq
    c, s = jnp.cos(ang), jnp.sin(ang)
    a, b = x[..., :half], x[..., half:]
    return jnp.concatenate([a * c - b * s, a * s + b * c], -1)


def ffn(p, x):
    y = rms(x, p["n2"])
    return (jax.nn.silu(y @ p["w1"]) * (y @ p["w2"])) @ p["w3"]


def delta_memory(p, cfg, x, state=None):
    """Gated delta rule over the sequence (Yang et al., 2024).

    The state is (B, heads, d_head, d_head), independent of the sequence length.
    Position t reads the state after its own write. Passing the returned state
    back in continues the same sequence.
    """
    B, T = x.shape[:2]
    H, dh = cfg.mem_heads or cfg.heads, cfg.mem_dim or cfg.d_head
    y = rms(x, p["n"])

    def split(w):
        return (y @ w).reshape(B, T, H, dh)

    def unit(z):
        return z / jnp.sqrt(jnp.sum(z * z, -1, keepdims=True) + 1e-6)

    q, k, v = unit(split(p["q"])), unit(split(p["k"])), split(p["v"])
    keep = jax.nn.sigmoid(y @ p["keep"] + p["keep_b"])
    write = jax.nn.sigmoid(y @ p["write"] + p["write_b"])
    if state is None:
        state = jnp.zeros((B, H, dh, dh))

    # Parallel form of the recurrence (the delta rule unrolled into a unit
    # lower-triangular system, as in Yang et al., 2024b). With
    # g[t] = prod keep[:t+1], the state after step t is
    #   S[t] = g[t] S0 + sum_{i<=t} (g[t] / g[i]) u[i] k[i]^T
    # and u solves (I + diag(write) A) u = write * (v - g S0 k).
    q, k, v = (jnp.swapaxes(z, 1, 2) for z in (q, k, v))           # (B, H, T, dh)
    write = jnp.swapaxes(write, 1, 2)[..., None]                   # (B, H, T, 1)
    log_g = jnp.cumsum(jnp.log(jnp.swapaxes(keep, 1, 2)), -1)      # (B, H, T)
    lower = jnp.tril(jnp.ones((T, T), bool))
    ratio = jnp.exp(jnp.where(lower, log_g[..., :, None] - log_g[..., None, :], -jnp.inf))
    g = jnp.exp(log_g)[..., None]
    a = write * jnp.tril(ratio * jnp.matmul(k, jnp.swapaxes(k, -1, -2)), -1)
    rhs = write * (v - g * jnp.einsum("bhij,bhtj->bhti", state, k))
    u = jax.scipy.linalg.solve_triangular(a + jnp.eye(T), rhs, lower=True, unit_diagonal=True)
    o = jnp.matmul(ratio * jnp.matmul(q, jnp.swapaxes(k, -1, -2)), u)
    o = o + g * jnp.einsum("bhij,bhtj->bhti", state, q)
    last = ratio[..., -1, :, None] * u                              # (g[-1] / g[i]) u[i]
    state = g[..., -1, :, None] * state + jnp.einsum("bhti,bhtj->bhij", last, k)
    o = jnp.swapaxes(o, 1, 2)
    o = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + 1e-5)
    return (o.reshape(B, T, H * dh) * p["gain"]) @ p["o"], state


def fake_quant(x, bits):
    """Symmetric per-vector rounding over the last axis, without gradient."""
    top = 2 ** (bits - 1) - 1
    scale = jnp.max(jnp.abs(x), -1, keepdims=True) / top + 1e-12
    return jnp.round(x / scale) * scale


def writer(params, cfg, tok):
    """Return final states (B,T,d) and the pre-RoPE bank keys and values."""
    B, T = tok.shape
    H, dh = cfg.heads, cfg.d_head
    x = params["emb"][tok]
    pos = jnp.arange(T)
    mask = pos[None, :] <= pos[:, None]
    if cfg.window:
        mask &= pos[:, None] - pos[None, :] < cfg.window
    for layer, p in enumerate(params["stem"]):
        y = rms(x, p["n1"])
        q = rope((y @ p["q"]).reshape(B, T, H, dh), pos[None, :, None])
        k = rope((y @ p["k"]).reshape(B, T, H, dh), pos[None, :, None])
        v = (y @ p["v"]).reshape(B, T, H, dh)
        z = jnp.einsum("bthd,bshd->bhts", q, k) / dh ** 0.5
        z = jnp.where(mask[None, None], z, -1e30)
        o = jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(z, -1), v)
        x = x + o.reshape(B, T, H * dh) @ p["o"]
        if cfg.memory and layer == cfg.stem_layers - 1:
            x = x + delta_memory(params["mem"], cfg, x)[0]
        x = x + ffn(p, x)
    y = rms(x, params["bank_n"])
    k_pre = (y @ params["bank_k"]).reshape(B, T, H, dh)
    v = y @ params["bank_v"]
    if cfg.bank_token:
        v = v + params["emb"][tok] @ params["bank_t"]
    v = v.reshape(B, T, H, dh)
    if cfg.bank_bits:
        k_pre, v = fake_quant(k_pre, cfg.bank_bits), fake_quant(v, cfg.bank_bits)
    return x, y, k_pre, v


def block_scores(params, cfg, u, q_pre, k_pre, idx_k):
    """Scores of every block, (B, n_blocks). Callers mask ineligible blocks."""
    B, T = k_pre.shape[:2]
    nb = T // cfg.block
    if cfg.index == "mean":
        a = k_pre.reshape(B, nb, cfg.block, cfg.heads, cfg.d_head).mean(2)
        return jnp.einsum("bhd,bjhd->bj", q_pre, a) / (cfg.heads * cfg.d_head ** 0.5)
    qi = rms(u, params["n_out"]) @ params["idx_q"]
    s = jnp.einsum("bd,btd->bt", qi, idx_k) / cfg.d_index ** 0.5
    s = s.reshape(B, nb, cfg.block)
    return jax.nn.logsumexp(s, -1)


def forward(params, cfg, tok, gold=None, rng=None, rounds=None, bridge=None):
    """Logits at the final position, plus selections and the auxiliary loss.

    `rng` switches on training-only exploration. `gold` (B,2) is used by the
    oracle reader: the hop-1 block in round one, the hop-2 block afterwards.
    `bridge` (B,) is the target of the first exit when `cfg.bridge` is set.
    The auxiliary loss comes back already weighted.
    """
    B, T = tok.shape
    H, dh, S = cfg.heads, cfg.d_head, cfg.block
    if T % S:
        raise ValueError("this study code expects whole blocks")
    nb = T // S
    rounds = cfg.rounds if rounds is None else rounds
    h, y, k_pre, v = writer(params, cfg, tok)
    pos = jnp.arange(T)
    k = rope(k_pre, pos[None, :, None])
    idx_k = y @ params["idx_k"] if cfg.index == "token" else None
    if idx_k is not None and cfg.index_bits:
        idx_k = fake_quant(idx_k, cfg.index_bits)

    blk = pos // S
    local = blk >= nb - 1 - cfg.local_blocks
    remote = jnp.arange(nb) < nb - 1 - cfg.local_blocks
    local_mask = jnp.broadcast_to(local, (B, T))

    u = h[:, -1]
    chosen, first, aux = [], None, 0.0
    for r in range(rounds):
        p = params["reader"][min(r, len(params["reader"]) - 1)]
        if cfg.round_emb:
            u = u + params["round"][min(r, cfg.rounds - 1)]
        y_u = rms(u, p["n1"])
        q_pre = (y_u @ p["q"]).reshape(B, H, dh)
        q = rope(q_pre, jnp.full((B, 1), T - 1))
        z = jnp.einsum("bhd,bshd->bhs", q, k) / dh ** 0.5

        bias = 0.0
        if cfg.read == "full":
            mask = jnp.ones((B, T), bool)
            sel = jnp.zeros((B, nb), bool)
        else:
            scores = block_scores(params, cfg, u, q_pre, k_pre, idx_k)
            if cfg.read == "oracle":
                g = gold[:, min(r, 1)]
                sel = jax.nn.one_hot(g, nb, dtype=bool) & remote[None]
            elif r == 0 or cfg.reselect:
                ranked = jnp.where(remote[None], scores, -1e30)
                _, top = jax.lax.top_k(ranked, cfg.k)
                sel = jax.nn.one_hot(top, nb, dtype=bool).any(1)
                if rng is not None and cfg.explore:
                    noise = jax.random.uniform(jax.random.fold_in(rng, r), (B, nb))
                    noise = jnp.where(remote[None] & ~sel, noise, -1.0)
                    _, extra = jax.lax.top_k(noise, cfg.explore)
                    sel = sel | jax.nn.one_hot(extra, nb, dtype=bool).any(1)
                if first is None:
                    first = sel
            else:
                sel = first
            mask = local_mask | jnp.repeat(sel, S, axis=1)
            if cfg.st_bias:
                s = scores * cfg.st_bias
                if cfg.st_center:
                    s = s - jnp.sum(s * sel, -1, keepdims=True) / sel.sum(-1, keepdims=True)
                b = s - jax.lax.stop_gradient(s)
                b = jnp.where(sel, b, 0.0)
                bias = jnp.repeat(b, S, axis=1)[:, None, :]
            if cfg.distill and rng is not None:
                full = jax.lax.stop_gradient(jax.nn.softmax(z, -1)).mean(1)
                mass = full.reshape(B, nb, S).sum(-1) * remote[None]
                tot = mass.sum(-1, keepdims=True)
                tgt = mass / (tot + 1e-9)
                logp = jax.nn.log_softmax(jnp.where(remote[None], scores, -1e30), -1)
                ce = -jnp.sum(jnp.where(remote[None], tgt * logp, 0.0), -1)
                aux += cfg.distill / rounds * jnp.mean(ce * jax.lax.stop_gradient(tot[:, 0]))
        chosen.append(sel)

        a = jax.nn.softmax(jnp.where(mask[:, None], z + bias, -1e30), -1)
        o = jnp.einsum("bhs,bshd->bhd", a, v).reshape(B, H * dh)
        u = u + o @ p["o"]
        u = u + ffn(p, u)
        if r == 0 and cfg.bridge and bridge is not None:
            early = rms(u, params["n_out"]) @ params["emb"].T
            lp = jax.nn.log_softmax(early, -1)
            aux += cfg.bridge * -jnp.mean(jnp.take_along_axis(lp, bridge[:, None], 1))

    logits = rms(u, params["n_out"]) @ params["emb"].T
    return logits, jnp.stack(chosen, 1) if chosen else None, aux
