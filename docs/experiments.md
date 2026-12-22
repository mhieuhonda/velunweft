# First experiments

The first milestone is a test of information loss, not a large training run. If a constrained packet makes the loop ineffective, scheduler work will not make the architecture competitive.

## 1. Establish correctness on a small reference

Implement full-sequence and incremental execution with the same weights in FP32. Save a handful of fixtures around block boundaries, empty remote candidate sets, exact ties, and packed input. In an independent reference, enumerate admissible indices before comparing the vectorized path.

- With all positions selected and padding masked, match the full-read loop at the same budget, up to the declared numerical tolerance.
- For the same forced token sequence, compare packet IDs, persistent state and logits across one-shot, chunked and incremental prefill. Perturb tokens in the future and verify earlier selection and logits are unchanged. Keep test scores away from near ties except for explicit tie cases, and report selection disagreements separately from logit error.
- Compare `R=0` against stem plus head. Change earlier rounds from zero to four while holding the evaluated position's budget and forced prefix fixed; neither its packet nor its logits should change. Also compare stem-only prefill plus final-position refinement with scoring every position.
- Compare a single unpadded sequence against batched or packed execution. Mask padding outputs, check that no other sequence's summary can be selected, and verify peak persistent KV bytes do not depend on `R`.

## 2. Isolate what the packet changes

Train the following controls on the same token stream and width where applicable. Give each its own training run; use inference-only swaps as diagnostics, since a model trained to see one read pattern can react badly to another.

| Row | Model | Question |
| --- | --- | --- |
| A | Stem only | How much does refinement add? |
| B | Stem + tied full-prefix read-only loop | How much usable signal is there with unrestricted reads and the same writer? |
| C | Stem + tied fixed packet, `W=1`, `k=2` | How much of that signal survives one selection? |
| D | Same packet capacity; reselect on every round | Is stale selection the bottleneck? |
| E | Fixed packet capacity, all-local or random remote blocks | Does content-based retrieval beat placement-only controls? |
| F | Same fixed packet, untied refinement blocks | Does weight tying limit the gains? |
| G | Standard dense GQA and a tuned top-1 MoE with GQA | Does the trade-off survive against alternatives? |
| H | LPT or Looped CED, scaled to the comparison budget | Does it beat a competitive cache-sharing loop? |

For D, use the C selector for round one. In later rounds score the same old block summaries using the current round's query groups **before** RoPE, keeping `W`, `k` and the candidate set fixed. If D recovers quality, repeat the comparison with both models using the refiner query to select at round one, then freeze that selection in one model. This check separates selection refresh from changing which query projection does the scoring. For E, fill the `k` remote slots with either the most recent eligible blocks or uniform samples without replacement, deterministically seeded by example and position. A held-out, synthetic gold-block oracle can insert marked evidence blocks where `k` allows it. The oracle is diagnostic: if even the oracle fails, more elaborate retrieval is unlikely to solve the capacity or model problem.

Run A–E first at the reference width with a pilot budget of 500M training tokens per model and one seed. Use the same pinned [FineWeb-Edu](https://arxiv.org/abs/2406.17557) training snapshot, an explicitly document-disjoint holdout, a shared 32,768-token tokenizer and a 2,048-token training context. Log the snapshot revision, split rule, sample order, optimizer settings, effective batch, measured and estimated compute, and checkpoint hash. Select learning rates with equal tuning budgets. Confirm finalists with at least three seeds at a larger budget. Use 8k and 32k evaluation in the pilot as labeled length extrapolation; confirm long-context findings with a matched context-length extension before any serving claims.

Use separate comparison regimes. The same-stem rows at fixed `R` and token count measure the mechanism, with unequal compute where reads differ. For architecture comparisons, compare both token-matched and training-FLOP-matched checkpoints, and report total and active parameters, forward FLOPs, KV bytes and training GPU-hours. Compare dense and MoE models at quality-matched serving points; exactly matching parameter count, active compute and quality at once is generally impossible. State which quantities are held fixed.

## 3. Measure language, retrieval and cost

- **Language modeling:** Report held-out NLL in nats/token by length and budget, alongside the round-zero model and a full-read control. Use the same tokenizer for comparisons. Report the full budget curve; a model need not improve monotonically.
- **Use of evidence:** Include single- and multi-needle recall, conflicting distractors and two-hop tasks with evidence in separate blocks. Stratify by distance, block boundary and number of evidence blocks. Report recall of all annotated evidence blocks among selected blocks and answer accuracy conditional on recall. Use [RULER](https://arxiv.org/abs/2404.06654) or [BABILong](https://arxiv.org/abs/2406.10149) task subsets once baselines clear chance. Include single-hop and multi-hop results separately: a mean score can hide the failure mode of a fixed packet.
- **Serving:** Use a common runtime and comparable optimized kernels. Measure one GPU and, only if supported by the replica sizes being compared, a multi-GPU serving case. Test prompt lengths 2k, 8k and 32k with a fixed 256-token generation workload, fixed batch sizes 1 and 8, plus a concurrency sweep. Report time to first token and p50/p95 time per output token, output tokens/sec at a fixed p95 latency target, peak GPU memory, and allocated KV and scratch bytes. Separate cold prefill, warm prefix hits and decode. Log GPU, runtime version, dtype, attention backend, caches, batching and interconnect. In microbenchmarks, time summary scan, top-k, gather and loop separately.
- **Cost:** Under the same quality and p95 latency targets, compute dollars per million output tokens as hourly replica cost times `1,000,000 / (3600 × sustained output tokens/sec)`. Include prefill in the concurrent load and report prompt lengths and cache-hit rate. Keep any single-kernel speedup separate from end-to-end serving numbers.

## 4. Decision gates

Freeze these gates before evaluating the confirmation runs. They are project targets, not observed values.

1. **Correctness gate:** Pass the invariance tests. Inspect and explain selector discrepancies near ties before interpreting system measurements.
2. **Packet gate:** At `R=4`, C should finish within `0.02` nats/token of B on matched-token validation and within 3 percentage points on multi-evidence accuracy at 32k where B is above chance. Check that B actually improves on A before applying this gate. Treat seed-to-seed spread and paired document or task bootstrap intervals as part of the decision; an inconclusive interval calls for replication, not a pass.
3. **Serving gate:** At a quality point meeting the same NLL and task margins against the best compared baseline, target at least 15% lower dollars per million generated tokens at 32k under a fixed p95 latency limit, with no more than 5% worse p95 latency at 2k under the same offered load. Choose the target load and latency limit on a separate calibration set and report the whole load curve.

If C loses and D recovers, test a single scheduled refresh as a new variant and charge it separately. If neither D nor the oracle recovers B, vary the packet capacity or test a writer that better encodes distributed evidence. If B cannot beat the stem or a FLOP-matched dense model, revisit the write/refine split itself. If the gain appears only against a weaker baseline or in a microbenchmark, leave the serving claim unproven.
