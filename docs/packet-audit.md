# What does a packet preserve across rounds?

**Research note · December 2026**

Velunweft uses one shared list of KV blocks for queries that can disagree across heads and change across rounds. This is an execution advantage and a modeling constraint. A poor answer does not tell us whether a better selector could have found a sufficient packet, whether the packet was too small for the different queries, or whether an earlier error changed the queries themselves.

The proposed experiment is a **same-state attention audit**. At selected rounds, run full attention and packet attention from the exact same private state on the same stem KV. Separately roll out a full-read reference, and use its queries to test what a fixed packet could cover in hindsight. The first comparison measures what was lost at a particular read. The second tests whether the architecture's packet constraint is binding, even with an idealized selector.

## 1. The exact effect of dropping entries from one head

Fix a prediction, a query head and its associated KV head. Let `I` be the visible positions and `P` a nonempty packet. Use the same post-RoPE keys and query, scaled logits, mask and value vectors for both reads. Write `p[j]` for full softmax attention over `I` and `α = sum(p[j] for j outside P)`. The packet uses `p[j] / (1 − α)` on `P`. Let `y_full`, `y_packet` and `y_outside` be the full, packet-conditioned and omitted-conditioned value means. Then:

```text
y_full − y_packet = α (y_outside − y_packet)
‖y_full − y_packet‖₂ ≤ α · diameter({v[j] : j in I})
```

The identity follows by splitting the full weighted average into its two conditional means; both means lie in the convex hull of the values. If nothing is omitted the difference is zero. Equivalently, the total variation between the two attention distributions is exactly `α`, and `KL(p_packet || p_full) = −log(1 − α)`. These are same-query results. They do not require the packet to contain the highest scoring entries.

Mass is an approximation measure with two opposite failure modes. Identical values make the head output exact regardless of omitted mass. Conversely, even a very low-mass omitted value can flip a prediction with a small downstream margin. [StreamingLLM](https://arxiv.org/abs/2309.17453) also shows that some high-attention tokens act as sinks. Report actual head-output error, the norm of the difference after the shared output projection, and answer behavior alongside mass. For GQA, compute per-query-head errors even when the heads share K and V. Their effects after the output projection can reinforce or cancel.

**Length matters even before a query changes.** If `m` entries are kept and `n` omitted, define `a` and `b` as the log-mean-exp logits of the kept and omitted groups. The omitted-to-kept mass odds are exactly `(n/m) exp(b − a)`. At 32,768 visible positions and a 256-position packet, retaining 95% of the mass requires `a − b ≥ log(127 × 19)`, about **7.79 scaled-logit units**. Uniform logits retain only `256 / 32,768 = 0.78125%` of the mass. These calculations explain why a fixed budget cannot promise a fixed mass threshold; they do not imply that a diffuse head needs a full read to preserve its output.

## 2. When a packet goes stale

Keep the bank and packet fixed and consider two queries at the same prediction position. If the scaled logits, after subtracting a common scalar shift, change by at most `ε` per visible key, the odds of omitted mass can change by at most a factor of `exp(2ε)` in either direction. Each group partition sum is multiplied by a factor in `[exp(−ε), exp(ε)]`; take their ratio. In particular,

```text
α_next ≤ exp(2ε) α / (1 − α + exp(2ε) α)
```

The shift is free because a common logit offset cancels in softmax. This makes the range of **projected change onto the bank** informative: half the range of the per-key logit changes is the smallest admissible `ε`. Measuring the query norm alone ignores directions that do not separate available keys. For `α=0.05`, the upper bound is about **0.125** at `ε=0.5`, and **0.280** at `ε=1`. Both extremes can occur in the two-group sketch when all omitted logits move together against all selected logits. Measure drift per head and check its relation to evidence changes; the bound does not say that every large drift needs a refresh.

### Following the recurrent error

Let `F` be the full-read update at a fixed checkpoint and bank. At round `r`, let `P_r` be the update with the packet the sparse trajectory actually selected. With `x_r` the full-read state and `u_r` the sparse state before that round, define the shadow error `δ_r = ‖F(u_r) − P_r(u_r)‖₂`. If `L_r` bounds the gain of the full-read update between `x_r` and `u_r`, then

```text
‖x_(r+1) − u_(r+1)‖₂ ≤ L_r ‖x_r − u_r‖₂ + δ_r
```

Add and subtract `F(u_r)` to get the inequality. With the same initial state, unrolling gives a sum of the shadow errors, each multiplied by the gains of the later updates. No smoothness of hard top-k selection is needed, since `P_r` here is the realized packet, not an interpolation between selections. We do not know useful `L_r` bounds for trained cells. A measured ratio between two states is a diagnostic of that pair, not a bound over other directions or inputs.

Run **one dense step from the sparse state** to measure `δ_r`; then compare the independent dense trajectory against the sparse one. A late dense step can repair the current read and still fail to undo earlier state damage. On forced identical tokens, that damage cannot propagate into Velunweft's persistent KV by design. During generation it can still change the emitted token, and therefore the future prefix. This differs from systems such as [SparseRepairer](https://arxiv.org/abs/2611.38285), which correct errors already written into cached states.

## 3. What the block summaries discard

- **One strong key can vanish in the mean.** For two blocks whose token logits are `[8, −8]` and `[1, 1]`, the first mean is lower (`0` vs. `1`), yet the first block holds **99.82%** of the mass among these four keys. Exp of the mean gives a lower bound on mean exp, by Jensen's inequality, when computed in the exact attention logit coordinates. The reference selector uses pre-RoPE features, so it does not even inherit that one-sided relation to the real logits.
- **A query average can erase a specialized read.** Give two heads in the same GQA group opposite queries and two opposite remote keys. If the resulting remote logits are `[8, −8]` and `[−8, 8]`, the average query ranks the blocks equally. Each head would use a different block under exact attention. A shared packet with one remote slot cannot satisfy both; one with two slots can, if the router preserves their disagreement.
- **The same issue can happen across rounds.** A packet with high initial mass may miss the head that addresses the next operand. Key dispersion, head disagreement and temporal drift are different factors. Change them one at a time before attributing a gain to refresh.

For an offline bound, a completed block with post-RoPE key center `c_b` and enclosing radius `ρ_b` gives a logit upper bound `U_b = (q · c_b + ‖q‖₂ ρ_b) / sqrt(d_head)`. Cauchy–Schwarz bounds the deviation from the center. Its unnormalized attention mass is at most `n_b exp(U_b)` for `n_b` visible keys. Sum these terms over all omitted blocks to get `U`; with exact selected partition sum `Z_P`, omission is at most `U/(Z_P+U)`. Compute the sums in log space using statistics of the actual stored keys, with conservative rounding if claiming a numerical bound.

This is an offline diagnostic in the current plan. [Quest](https://arxiv.org/abs/2406.10774) uses key ranges to score pages, and [Canopy](https://arxiv.org/abs/2612.21620) already uses ball and channel-range bounds to bound retained mass. Canopy reports that its certified prefill mode needs nearly dense query–key coverage in its evaluated setup; larger bounds do not earn a free guarantee. [vAttention](https://arxiv.org/abs/2510.05688) takes a complementary sampling approach to approximation error. Here the primary comparison uses exact shadows, and compares upper-bound tightness across recurrent rounds only after that measurement is in place.

## 4. A head-aware selector with the same packet shape

First use an offline objective to ask whether **any** fixed packet can cover the relevant query heads. Let `ℓ_h` be a head's mass on the always-visible local region; let `m[h,b]` be its full-attention mass on remote block `b`. For a remote subset `B`, define the gain over keeping only the local region:

```text
gain(B) = sum over heads h of w[h] · log(1 + sum(m[h,b] for b in B) / (τ + ℓ_h))
```

Use nonnegative `w[h]`, initially uniform, and positive `τ`, initially `0.05`. The concave transform gives diminishing returns to covering a head whose evidence is already well represented. Because `ℓ_h` is in the denominator, the same remote mass matters less for a head already well served by the local packet. For a hindsight selector shared across multiple rounds, replace `h` with `(round, head)` and fix the weights before scoring.

With fixed masses this objective is monotone submodular: the increment from a block decreases as the current covered mass grows. For an unconstrained choice of up to `k` remote blocks, greedy selection gets at least `1 − (1 − 1/k)^k` of the optimal gain. At each step one of the optimal `k` blocks has marginal gain at least the remaining gap divided by `k`. This yields a **75% bound at `k=2` for this objective**, with no claim about optimal answer accuracy. For the audit, enumerate all pairs when affordable and report the actual greedy gap. To use this selector with the refresh prototype, pin the first block chosen by greedy. At the refresh, score it as already selected and choose the single allowed new block by marginal gain.

Only if the audit finds a substantial selector gap, compare these inexpensive proxies:

1. Compute each head's score against the same pooled pre-RoPE keys as the original selector, instead of averaging queries. Normalize over eligible remote blocks and apply the objective with `ℓ_h=0`. This isolates head disagreement but can overvalue heads that barely attend beyond the local region.
2. Use means of **post-RoPE** stored keys, with the actual head query and scale. Approximate each remote block's partition sum as `n_b exp(q · mean(K_b) / sqrt(d_head))`. Include the exact local partition sum before normalizing. This supplies a position-aligned local prior. It can still overestimate the relative local mass because the pooled remote partition sums underestimate high-variance blocks.
3. Compare equal-budget grouped versions of these scores and an offline exact-mass oracle. Check the effects of coordinate frame, head aggregation and local normalization separately before combining any of them with learned retrieval supervision.

These versions still choose one list of remote blocks and do not change the packet gather, its shape, or the persistent KV. Replacing the pre-RoPE summary with a post-RoPE mean uses the same number of stored scalars; retaining both for diagnostics does not. With 510 eligible blocks, 12 query heads, four KV heads and head width 64, per-head scoring uses about **0.783 MFLOPs** of dot products versus **0.261 MFLOPs** for the grouped selector. Computing exact local partition sums independently over 128 positions adds about **0.197 MFLOPs** of dot products. Softmax, greedy selection and extra kernel work are separate. Profile reuse of summary loads across heads rather than inferring HBM bytes from this FLOP ratio.

[Native Sparse Attention](https://arxiv.org/abs/2502.11089) already aligns selective reads with grouped KV execution; [FlexPrefill](https://arxiv.org/abs/2502.20766) adapts sparse coverage to attention heads; [IndexCache](https://arxiv.org/abs/2603.12201) and [You Only Index Once](https://arxiv.org/abs/2606.06467) reuse indices across depth. The question here is which evidence a rectangular, shared packet can preserve across both heads and a changing recurrent query, and where that common shape stops being worth its cost.

## 5. Audit order and causal controls

Use the same prefixes, checkpoint, bank and block alignment on every row. Start on a subset of answer positions in the [capability workloads](capability-eval.md#1-workloads-that-separate-reading-from-reasoning). Store per-block mass and projected value errors, rather than an entire attention matrix. Full-read references are diagnostic when the checkpoint was trained with sparse reads; a separately trained full-read model remains necessary for architecture comparisons.

| Comparison | What it can establish |
| --- | --- |
| The actual packet vs. exact best fixed packet on the *same logged queries* | How much coverage could improve without changing the packet shape or adding a refresh. For the multi-round oracle, these are hindsight queries. Its optimized score upper-bounds the fixed-packet score for those queries, not the model's achievable accuracy. |
| Exact best fixed packet vs. best scheduled one-slot change under the same capacity and pinning rule, on the *same logged queries* | How much of the coverage loss is due to a time-varying need rather than a weak initial ranking. As a separate diagnostic, allow independent per-round packets to measure the extra freedom. |
| Packet vs. full read from the sparse state, followed by the same remaining policy | Whether repairing a particular read can change the final answer. Compare one-round replacements to equal-cost random round choices. Log changes to later selected blocks. Repeat holding later packet IDs fixed to isolate the effect that does not go through rerouting. |
| Full read from the sparse state vs. an uninterrupted full-read trajectory | Whether earlier recurrent errors matter after a later read is repaired. Match the prediction position and round count. |
| Gold operand packet, matched distractor and counterfactual operand edits | Whether covered mass corresponds to evidence use. A low omitted mass that misses the operand is a failure of the proxy, not proof that selection is good enough. |

Log omitted mass quantiles by head, round, context length and evidence layout; include absolute and relative output error, first missed operand, wrong-to-right and right-to-wrong answer transitions. Compare proxy variants at equal packet capacity and separately at equal measured latency. If hindsight coverage is high but live coverage is poor, improve ranking. If best fixed coverage is low and a one-slot replacement recovers it, investigate refresh. If both cover the evidence but the answer still fails, work on the refiner or the training signal. If strong mass differences do not predict output changes, stop using mass as the main selection target for that slice.

## Numerical checks

Checked the head-output identity, value diameter bound, two-sided drift bound and page mass bound on **8,192 generated attention rows** in double precision. The largest identity residual was `3.61e−16`; no checked inequality exceeded a `1e−12` tolerance. With **4,096 generated coverage tables**, exhaustive comparison of every pair against greedy on eight remote blocks found a minimum greedy-to-optimal gain of about `0.949` in those examples. The worst-case guarantee remains `0.75`.

The attention fixtures draw 12 four-dimensional keys, 12 three-dimensional values, then two four-dimensional queries per row. Partition the keys into three consecutive pages of four and retain the first page. Then, without resetting the generator, draw each coverage table as four rows of nine independent uniform weights (one local bin plus eight remote), and normalize each row. Pseudorandom draws use `s ← (1664525 s + 1013904223) mod 2^32`, starting at `1729`; use `s/2^32` for coverage weights and `2s/2^32−1` for keys, values and queries. These are numerical sanity checks of the analysis, without trained model weights.
