# Architecture specification

Velunweft has three components: a causal stem, a deterministic block selector and a weight-tied refinement block. The stem is the only producer of persistent model state. The selection belongs to one prediction and is discarded after use. This document defines the fixed-packet reference; the [capability track](capability.md) specifies a separate refresh variant.

## 1. Causal stem

Index input tokens from zero. Position `i` has seen `x[0:i+1]` and predicts `x[i+1]`. The stem is `L_s` untied, pre-RMSNorm Transformer blocks with full causal grouped-query attention (GQA), rotary positions (RoPE) on Q and K, and SwiGLU feed-forwards. Each block writes its normal autoregressive KV entry for `i`. There is no separate global KV projection: the last stem block's cache is also the refinement memory.

Let `h_i` be the final stem state. The selector uses the last stem block's **pre-RoPE** queries and keys. Its KV packet uses **post-RoPE** keys and the original values. Query heads are partitioned into equal groups, one group for each KV head, in both the stem and the refinement block.

## 2. Read once: select a fixed packet

Divide positions into disjoint blocks of `S` tokens, aligned at the start of each sequence. When block `j` completes, store `a_j[g]`, the mean of its pre-RoPE keys for KV head `g`. In the same order as the input positions, accumulate each mean in FP32 and cast the completed summary to the cache dtype. Incremental inference needs one running accumulator per sequence; it need not store old pre-RoPE keys.

For position `i` in block `p = floor(i/S)`, use the following procedure:

1. Include the visible part of `p` through `i` and up to `W` preceding complete blocks. The local region is block-aligned; its size varies within the current block.
2. For each KV head `g`, average the selector queries of the query heads in its group to obtain `q_i[g]`. Score the older complete blocks `j < p - W` in FP32 by `sum_g dot(q_i[g], a_j[g])`. Select up to `k` blocks by score, preferring the lower block index on ties. Use this single selection for all refinement heads.
3. Gather the original K and V for the chosen blocks and the local region. Sort valid indices by absolute position. Right-pad to `M = (1 + W + k)S` and mask the padding in attention. Missing blocks contribute no tokens. There is always at least one valid slot for a real prediction: position `i` itself.

The packets are sets of exact KV entries, with no duplicates. Block means are used only to rank candidates. The selector has no separate trainable weights and hard selection passes no gradient through block IDs. The stem's normal attention and gradients through gathered K and V still train the shared projections. Block averages may hide an isolated fact or rank poorly for a query that changes meaning during refinement; both are core risks of v0.1.

For example, with `S=4`, `W=1`, `k=2` and `i=21`, blocks 0–3 are candidates. If blocks 1 and 3 win, the packet contains positions `4–7`, `12–15` and `16–21`, followed by two masked slots. Positions `22–23` are invisible even if a parallel prefill call has already computed their keys.

## 3. Refine the current prediction

Start with `u = h_i`. For each of `R` rounds, run the same two residual updates:

```text
Q = RoPE_i(W_Q RMSNorm_a(u))
v = u + W_O GQA(Q, packet.K, packet.V, packet.mask)
u = v + SwiGLU(RMSNorm_b(v))
```

Here `GQA` is the concatenation of the scaled dot-product attention outputs for all query heads, before the `W_O` projection. `Q` uses the original absolute position `i` in every round. Both norms, both projections and the feed-forward are shared across rounds, with no step-specific parameters. The block never projects new K or V and does not attend to other positions' refined states. Final logits come from `RMSNorm_out(u)` and a bias-free vocabulary projection tied to the embedding matrix. At `R=0`, skip selection and refinement entirely.

Reference execution:

```text
h, layer_kv, selector_q, summaries = causal_stem(tokens)
for i in positions_with_requested_logits:
    u = h[i]
    if R[i] > 0:
        packet = select_and_gather(i, selector_q[i], summaries, layer_kv[-1])
        repeat R[i] times:
            u = refine(u, packet, position=i)
    logits[i] = tied_vocab_projection(RMSNorm_out(u))
```

## 4. Invariants and their costs

**Prefix causality.** The stem is causal, and selection can only see visible local positions and completed older blocks. Each update uses only the current state and those K/V. By induction over rounds, `logits[i]` depends only on the prefix through `i` and the budget at `i`. Packed training must reset positions, block boundaries and masks per sequence.

**Budget-independent history.** Cached K/V and summaries are functions of the input prefix and stem weights. For a fixed checkpoint, positions, and input token IDs, earlier refinement budgets cannot affect a later prediction evaluated at the same current budget. Consequently, prompt positions that do not need logits can skip refinement without changing generation at the first requested position. This statement is conditional on identical tokens: sampling with a different budget can change the prefix. Parallel prefill and incremental decode implement the same function in exact arithmetic; near-tied selector scores can expose finite-precision differences.

**No cross-position refinement.** A token's refined state cannot write a result into future tokens' KV. Later positions can use their own stem states and the generated token IDs, but cannot directly read prior private computation. Repeated private attention may help combine facts already in the packet. It cannot increase its addressable context, even though the initial state and stored K/V are themselves contextual.

## 5. Reference configuration and training

| Setting | v0.1 reference |
| --- | --- |
| Model width, query heads, KV heads, head width | `768`, `12`, `4`, `64` |
| Stem depth and feed-forward width | `4`, `2048` |
| Refiner feed-forward width | `1536` |
| Block size, preceding local blocks, retrieved blocks | `S=64`, `W=1`, `k=2` |
| Packet capacity | `M=256` positions |
| Vocabulary | `32,768`, tied input/output embeddings |
| Tested round counts | `R in {0, 1, 2, 4}` |
| Position encoding and block options | Standard RoPE, base `10,000`; RMSNorm epsilon `1e-5`; no biases or dropout |

The first comparisons train fixed `R` models with standard next-token cross-entropy through the unrolled graph. Test multi-budget training separately: draw one budget per microbatch with probabilities `10%, 20%, 30%, 40%` for `R=0,1,2,4`, respectively, and compute cross-entropy only at that budget. Record the realized budget histogram and training compute; in mixed training, all ranks sharing a synchronous update use the same budget draw per microbatch. Report each exit's quality independently. This is a recipe for the first experiment, not an assumption that loss improves with every round.

Serving starts with a fixed budget per request. A later policy can select `R` from the causal stem state, evaluated against constant and random budgets at equal mean compute. That policy needs its own evidence of quality and net cost savings. No learned stopping, retrieval supervision, or extra context refresh is required to test v0.1.
