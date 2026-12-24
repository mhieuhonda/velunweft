"""Synthetic lookup tasks used by the selector study.

A sequence is `n_rec` key/value records, a flag token and a query key:

    k0 v0 k1 v1 ... k30 v30 FLAG kq

With the default 31 records the length is 64. Records form two-step chains
(a -> b, b -> c) placed independently, plus one unpaired record. `FLAG_1` asks
for b given a, `FLAG_2` asks for c given a. All keys and values inside one
sequence are drawn without replacement, so every lookup has one answer.
"""

import numpy as np

N_SYM = 96
FLAG_1 = N_SYM
FLAG_2 = N_SYM + 1
VOCAB = N_SYM + 2
FILLER = N_SYM + 2      # used only by the split task, which needs vocab >= N_SYM + 3


def batch(rng, size, n_rec=31, hops=None, block=4, n_sym_pool=N_SYM):
    """Return tokens, answers, hop counts, gold blocks and the bridge value.

    The bridge is the value of the first lookup: the hop-1 answer.
    """
    n_chain = n_rec // 2
    n_sym = 3 * n_chain + 2 * (n_rec - 2 * n_chain)
    if n_sym > n_sym_pool:
        raise ValueError("not enough symbols for this many records")
    length = 2 * n_rec + 2

    sym = np.argsort(rng.random((size, n_sym_pool)), axis=1)[:, :n_sym]
    a = sym[:, :n_chain]
    b = sym[:, n_chain:2 * n_chain]
    c = sym[:, 2 * n_chain:3 * n_chain]
    keys = np.concatenate([a, b, sym[:, 3 * n_chain::2]], axis=1)
    vals = np.concatenate([b, c, sym[:, 3 * n_chain + 1::2]], axis=1)

    # slot[s, r] is the position of record r after shuffling.
    slot = np.argsort(rng.random((size, n_rec)), axis=1)
    tok = np.empty((size, length), dtype=np.int32)
    row = np.arange(size)[:, None]
    tok[row, 2 * slot] = keys
    tok[row, 2 * slot + 1] = vals

    if hops is None:
        hop = rng.integers(1, 3, size)
    else:
        hop = np.full(size, hops)
    chain = rng.integers(0, n_chain, size)
    r = np.arange(size)
    tok[:, -2] = np.where(hop == 1, FLAG_1, FLAG_2)
    tok[:, -1] = a[r, chain]
    ans = np.where(hop == 1, b[r, chain], c[r, chain])

    gold1 = (2 * slot[r, chain] + 1) // block
    gold2 = (2 * slot[r, n_chain + chain] + 1) // block
    gold2 = np.where(hop == 1, gold1, gold2)
    gold = np.stack([gold1, gold2], axis=1)
    return (tok, ans.astype(np.int32), hop.astype(np.int32), gold.astype(np.int32),
            b[r, chain].astype(np.int32))


def split_batch(rng, size, n_rec=8, gap=6, block=4, n_sym_pool=N_SYM):
    """Facts whose two halves are far apart and share only a tag.

        k0 t0 ... k7 t7  <filler>  t' v' ... t" v"  FLAG_1 kq

    The first half binds keys to tags, the second binds tags to values, each in
    its own random order. The answer is the value whose tag belongs to `kq`.
    A writer with a short window cannot put `kq` and its value in one bank
    entry. Returns tokens, answers, hop counts (all 1), the two gold blocks and
    the tag.
    """
    n_sym = 3 * n_rec
    if n_sym > n_sym_pool:
        raise ValueError("not enough symbols for this many records")
    length = 4 * n_rec + gap + 2
    sym = np.argsort(rng.random((size, n_sym_pool)), axis=1)[:, :n_sym]
    key, tag, val = sym[:, :n_rec], sym[:, n_rec:2 * n_rec], sym[:, 2 * n_rec:]
    slot_a = np.argsort(rng.random((size, n_rec)), axis=1)
    slot_b = np.argsort(rng.random((size, n_rec)), axis=1)
    base = 2 * n_rec + gap
    tok = np.full((size, length), FILLER, dtype=np.int32)
    row = np.arange(size)[:, None]
    tok[row, 2 * slot_a] = key
    tok[row, 2 * slot_a + 1] = tag
    tok[row, base + 2 * slot_b] = tag
    tok[row, base + 2 * slot_b + 1] = val
    r = np.arange(size)
    pick = rng.integers(0, n_rec, size)
    tok[:, -2] = FLAG_1
    tok[:, -1] = key[r, pick]
    gold = np.stack([2 * slot_a[r, pick] // block, (base + 2 * slot_b[r, pick]) // block], 1)
    return (tok, val[r, pick].astype(np.int32), np.ones(size, np.int32), gold.astype(np.int32),
            tag[r, pick].astype(np.int32))
