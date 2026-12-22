# Evaluating retrieval and reasoning capacity

The questions are whether extra depth improves reasoning, whether a second read helps beyond a wider fixed packet, and where the trade-offs move as capacity and compute change. Report accuracy, parameters, inference FLOPs, memory and latency separately. A result can be parameter-efficient and still be slow.

## 1. Workloads that separate reading from reasoning

Use the same inputs, tokenizer, answer format and train/test split across controlled models. Calibrate budgets on validation. Freeze tasks, effects of interest, seeds and the test set before confirmation.

| Workload | What changes | What it tells us |
| --- | --- | --- |
| Single lookup with a provided bridge | Ask directly for the object of an entity lookup. Randomize where it appears and match distractors to the multi-hop task. | Detect poor retrieval or formatting before evaluating composition. |
| Fresh two-hop lookup | Generate `subject → bridge` and `bridge → answer` records from separately sampled tables for every example. Place the supporting rows in different older blocks, among distractor relationships with matching answer distributions. Also generate same-block and near-query controls. | The cross-block case tests whether a new query after a read can recover missing evidence. The within-block cases test whether the same depth helps when evidence already fits. |
| Composition with supplied operands | Present the correct operands in the local packet, then vary the number of familiar operations and use noncommutative operations where operand order matters. Compare against a variant in which operators point to operands by arbitrary names. | Separate executing a composition from discovering what to compute with. |
| Natural evidence | Use [MuSiQue](https://arxiv.org/abs/2108.00573) with the same provided paragraphs for all models. Append distractors from a disjoint pool to obtain the target lengths and verify that the support remains intact. Split by source where the metadata allows. | Check whether benefits transfer beyond record templates. Use the two-hop subset first; report higher-hop slices separately. |
| Closed-book and short context | Held-out LM NLL; a factual QA subset with no evidence; short supplied-evidence prompts with evidence already local. | Estimate what the small model gives up and whether there is any reason to refresh on simple inputs. |

Hold out complete generated tables, writing templates and layouts. Vary context length, block offset and distractor density independently of the number of reasoning steps. Run near and far evidence placements at 2k and 8k; confirm at 32k only after a matched context extension. For genuine depth extrapolation, also include deeper compositions at the same context length and test beyond the **trained** round count. A result for a three-hop question with one refresh does not prove that the design can fetch three operands in sequence.

For fresh lookup, produce paired variants by swapping the bridge, editing the answer at the correct bridge, and editing a distractor. Require the predicted answer to change the right way on the first two edits and stay the same on the third. Shuffle record order independently of labels. Establish empirical chance and evaluate question-only prompts to check for answer priors. Use one-token answers on the synthetic track so that hidden rounds and generated scratch tokens cannot become entangled by accident. If an explicitly generated reasoning trace is allowed, record its total length and score the final answer separately.

## 2. Controls and interventions

Train rows that differ in one operation where possible. For ablations on a frozen checkpoint, report both the intervention and the trained control: a swap can break a model because it changes the training distribution.

| Control | Match or intervention | Interpretation |
| --- | --- | --- |
| Fixed packet, same `q(h_i)` | Same writer, weights architecture, `M` and `R`, with the initial selection held through every round. Also test larger fixed `R`. | Is reading later more useful than just thinking longer? |
| Scheduled, non-adaptive replacement | Fetch the third-ranked block from `q(h_i)` after round two. Keep first-ranked pinning. At matched `R`, this sees up to the same number of distinct blocks with the same packet width. | Is a state-conditioned query doing more than increasing the number of visited blocks? |
| Wider static packet | Read all three remote blocks up front with the same scorer. This has one scan, a larger packet, and the same upper bound on the number of unique entries seen. | Can static coverage match the gain more cheaply? |
| Full-read loop and per-round reselect | Same writer and refiner; respectively allow every visible KV or a new sparse selection each round. | Diagnose what sparse reads leave on the table; account for extra compute. |
| Gold second read and matched distractor | Hold the checkpoint and first phase fixed. Substitute the known next block at the refresh, or a distractor at a similar distance. Report failures where there is no admissible gold replacement separately. | A large gap to the gold read points to addressing. Low accuracy with gold evidence points to execution or to an earlier failed read. |
| Query-source swap | On paired synthetic examples with the same tables but different bridge questions, replace the second query with the donor's after projection. Hold the recipient's `u_2`, cached bank and first packet fixed. Include shuffled and first-query donors. | If the fetched block follows the donor bridge more often than the controls, the query influences operand access. This does not show that the query carries the complete reasoning state. |
| Dense and recurrent comparisons | Tune a dense GQA decoder, a cache-sharing loop and a trace-generating dense decoder under comparable training or inference budgets. | Test whether a result is specific to a baseline or an evaluation constraint. |

Report the bridge and next-operand block recall separately. Partition accuracy by whether the initial packet contained the needed blocks, whether the refresh retrieved the missing block, and whether it preserved or evicted earlier evidence. Those conditional partitions help explain failures; use the **same full test set** for primary comparisons. Track `wrong → correct` and `correct → wrong` between budgets. A stable or confident output can still be wrong.

The [packet audit](packet-audit.md) adds a same-state full-read control. Use it before attributing an answer change to the final selection; mistakes in earlier reads can already have changed the query.

## 3. Scale without hiding costs

Begin with a configuration small enough to repeat experiments across seeds and interventions. If the mechanism survives those tests, vary stem depth, refiner width and repeated rounds independently before fitting any trend across scales. Tune dense depth and width on validation under the same tuning allowance. Report total and non-embedding counts alongside applied linear weights per token, including repeated weights.

Keep these comparisons separate:

1. **Token-matched training:** Same corpus order, number of tokens, labeled evidence, tokenizer, context extension and post-training examples. Differing training FLOPs are expected. Check answer-only data and evidence supervision as separate conditions; allow baselines to use the same labels, for example through a compatible retrieval head or an evidence-ID prediction objective that is charged to them.
2. **Training-compute matched:** Match estimated training FLOPs, accounting for effective unroll depth, evidence score losses and backward passes. Publish token counts and GPU-hours. Include a token-matched comparison so a compute cap does not quietly turn a baseline into a data-starved model. [Hoffmann et al.](https://arxiv.org/abs/2203.15556) and [SmolLM2](https://arxiv.org/abs/2502.02737) give reasons to keep data exposure visible.
3. **Inference-compute matched:** Use a common prompt distribution. Set per-request FLOP caps, including prefill, all rounds, all generated tokens, and any extra samples, routing or verifier costs. Estimate FLOPs by operation rather than parameter count alone. Let dense and looped comparators use explicit reasoning, revisions or self-consistency within the same cap. Evaluate the single final answer chosen without test labels. If a configuration cannot complete a forward pass at a cap, report infeasibility rather than scoring it as wrong.
4. **Deployment matched:** On comparable hardware and runtime, plot accuracy against p95 request latency, peak memory and cost per 1,000 requests on the same task mix. Include the cost of additional scans and compare at common load, with batching and caching measured. Show quality at several fixed budgets and the best validation-chosen serving policy; do not claim that equal FLOPs imply equal latency.

Do the main study without an external teacher or test-time retrieval. If testing distillation later, give the same verified traces to baselines, report teacher generation and filtering compute separately, and label the result as a different training regime. The same applies to verifier-guided search or access to more evidence.

## 4. How to interpret outcomes

1. **Mechanism.** Train the fixed packet, scheduled replacement and state-conditioned refresh on the same records at the same round count. An answer gain paired with better next-operand recall supports an addressing explanation. Answer gains without better recall, or better recall without answer gains, need different explanations. Use the query-source intervention, wider static packet and full-read loop to distinguish them.
2. **Transfer.** Report per-seed results and paired intervals over input groups. Group counterfactuals by source item and group natural examples by shared documents when computing intervals. If the synthetic and natural results disagree, report where the disagreement begins rather than folding the tasks into one score.
3. **Capacity.** Plot quality across the tested widths, depths and inference caps. Compare closed-book, short-context and LM results alongside evidence-grounded reasoning. Unstable findings and negative results still identify which changes are worth testing next.

Only after the fixed-budget curves are positive should Velunweft learn to allocate compute. Collect paired outcomes at the short and long exits on training examples; a useful label is `correct_long - correct_short`, which counts both repairs and spoils. Estimate the expected benefit from causal features available at the decision point, and spend an extra stage only when its expected benefit justifies its measured cost. Calibrate on validation, then compare to a constant policy and random allocation at the same mean compute with an identical per-request cap. If neither routing nor additional depth helps once all operands are supplied, shift the smaller-model effort to the core computation or training signal.
