# Capability track: spend depth where it can change the answer

**Research note · December 2026**

The first credible target is a Velunweft model that beats a tuned dense model with at least four times as many parameters on open-book, multi-step reasoning, under the same inference compute budget. Both models get the same evidence. The smaller model should win by doing more useful work with that evidence. This target says nothing about which model knows more facts without the prompt or which one is better at general language modeling.

The original [fixed-packet design](architecture.md) saves work when the first read finds everything. Its weakest case is a question whose second search term is itself an answer to the first search. For that case, the capability prototype adds **one state-conditioned packet refresh**. It uses the same writer, the same recurrent weights and the same packet capacity. The hypothesis is that changing *what the model can see* after an intermediate computation is a better use of the budget than adding more rounds over the first packet.

## What existing results justify

| Evidence | Implication for Velunweft |
| --- | --- |
| [Ouro](https://arxiv.org/html/2510.25741v2) report that their 1.4B and 2.6B looped models match 4B and 8B standard models on most of their benchmarks after pretraining on 7.7T tokens. | Weight reuse can be competitive at LM scale. Architecture, data and unrolled computation all matter; the parameter ratio alone cannot establish efficiency. |
| [Chen et al.](https://arxiv.org/abs/2603.21676v3) show strong depth extrapolation on a structured graph task; on two sequence tasks their recurrent model comes within two points of fixed-depth models with 4–6.4× more parameters. [Guilhot et al.](https://arxiv.org/abs/2612.12889v1) find that more rounds fail to repair extrapolation when operands are hard to locate, whereas supplying operand positions helps. | Test locating evidence and computing with it separately. An oracle that supplies operand positions is a diagnostic, not a fair baseline. |
| [Mu and Wang](https://arxiv.org/abs/2610.34639) find that later Ouro queries can redirect two-hop retrieval on synthetic inputs. Their natural-question evidence is weaker. [DiscoLoop](https://arxiv.org/abs/2607.00341) further separates a decodable bridge entity from a bridge representation that works as a query. | A probe that decodes a bridge cannot show that the model uses it. Intervene on the query and test which evidence the model actually fetches. |
| [Snell et al.](https://arxiv.org/abs/2408.03314) find conditions where an inference-compute-matched smaller model outperforms a 14× larger one on math problems, especially when the small model already has some chance of solving them. [TRM](https://arxiv.org/abs/2510.04871) shows how far a specialized recursive model can go on puzzles. | Pick a task where the small model can already perform one step. Neither result supports a general claim that extra depth replaces knowledge or capacity. |

[End-to-End Memory Networks](https://arxiv.org/abs/1503.08895) already make recurrent reads, and [IRCoT](https://arxiv.org/abs/2212.10509) uses intermediate text to redirect external retrieval. [ZoomR](https://arxiv.org/abs/2604.10898) selects exact cached detail using summary keys during long reasoning traces. [You Only Index Once](https://arxiv.org/abs/2606.06467) explicitly shares both KV and retrieval indices across cross-decoder layers. The test here is the trade-off between those patterns: can one additional retrieval **inside a prediction**, based on its private state, retain most of the benefit of dynamic retrieval while keeping the writer and the per-round shape fixed?

## Why one more read can matter

Consider an isolated reader. There is a directory containing a uniformly selected address among `N` payload blocks. Each payload is an independent uniform label among `A` choices. The reader initially receives no information about the directory address or the labels; a read of the directory reveals the address. Give both readers the directory for free, but require the static reader to commit to its `k` payload addresses **before** seeing the directory. The adaptive reader may choose a payload address afterward.

The static reader succeeds whenever it chose the target block (`k/N`). Otherwise the unread label is independent of everything it observed, so the best guess is right with probability `1/A`. Its optimum is `k/N + (1 - k/N)/A`, regardless of the amount of computation it does after reading. The adaptive reader can succeed with one payload read after the directory. For `N=8`, `A=4`, exhaustive enumeration of all `4^8` payload tables and eight addresses gives:

| Exact reader | Correct out of 524,288 | Accuracy |
| --- | ---: | ---: |
| Two static payload blocks | 229,376 | 43.75% |
| Three static payload blocks | 278,528 | 53.125% |
| Directory followed by one adaptive payload block | 524,288 | 100% |

To reproduce the enumeration, choose static slots `[0,1]` or `[0,1,2]`, guess label `0` on a miss, and score each of the eight target addresses for every base-4 table of eight digits. These rates are properties of a small lookup protocol, not benchmark results. A trained stem can carry information from the entire prefix in its output and KV, and its block summaries can expose a shortcut. The point of the protocol is to motivate experiments that measure if the learned model actually needs the second read.

## Reference prototype: refresh one remote slot

Use the v0.1 stem, `S=64`, `W=1`, two remote blocks, `M=256` slots and the same `refine` function. Define `q(u)` as the group-average of the refinement block's `W_Q RMSNorm_a(u)` **before** RoPE. Score the same last-stem block summaries by dot product as in v0.1. Using `q(h_i)` in the first read makes this a deliberate change from the original selector; the matched fixed-packet control must use it too.

1. At `R > 0`, select the two highest-scoring eligible remote blocks with `q(h_i)`, retaining their rank separately from gather order. Include the v0.1 local region. Run up to two rounds with that packet.
2. If `R > 2`, keep the local region and the **first-ranked** original remote block. Use `q(u_2)` to select the highest-scoring eligible remote block outside the initial selection. Replace the second-ranked original block with it. If there is no unselected candidate, keep the original packet and skip the scan.
3. Continue the same tied refinement from `u_2` through round `R` over the revised packet. At `R=0` use the stem head without selection. All score ties prefer the lower block ID. For the first runs, use fixed `R=4`, then fixed `R=8`; add no further lookups when moving the exit from four to eight. The `R=2` exit on either run uses the same first two rounds and no refresh.

Pinning the first-ranked block gives the second phase somewhere to recover the bridge. If the bridge was in the evicted block, the model can use only what the private state retained from it or what it already knew through the stem. Log this case separately. Keeping both original blocks and adding a third might be better; that is the larger static packet control before considering a wider dynamic variant. Do not require every task to follow a fixed intermediate token or attach a learned stopping rule to the first prototype.

**Causality and prefill.** Both queries are functions of the current prefix: the later one also depends on reads from that same prefix. Selection cannot reach future tokens. Both packets and the private state are discarded after the prediction. For fixed input IDs and positions, changing earlier prediction budgets still cannot affect later KV or a later fixed-budget prediction. Prompt positions that do not need logits still run only the stem.

**Cost.** There are at most two scans, `M` attended slots per round and `M+S` distinct visited positions in total. A materialized inference implementation can replace a slot in place after the preceding reads complete; gather order can differ from the logical sorted order if positions and masking match and numerical tolerance is respected. Do not assume in-place overwrite is safe for tensors retained by autograd. At the end of a 32,768-token prefix, a second scan of 510 old blocks costs about 0.261 million dot-product FLOPs and consumes up to 255 KiB of BF16 summary input before locality effects. A newly selected 64-token KV block contains 64 KiB of payload. Measure top-k, copy and synchronization separately; these bytes are logical inputs, not measured HBM traffic. Relative to a full-prefix refinement loop, the prototype bounds each extra round's attention; it does not reduce the stem's full-prefix work.

## Teach the query to find useful evidence

Hard selection does not learn from changes in block IDs through the answer loss. Start with answer-only training and compare the same architecture with **retrieval supervision** on examples with trustworthy, ordered evidence. Put the auxiliary loss on the scores, not on an assumed latent thought:

```text
L(score; candidates, positives) =
    logsumexp(score[j] for j in candidates)
    - logsumexp(score[j] for j in positives)
```

At the first read, the positive set contains eligible blocks with the first operand. At the second read, it contains eligible blocks holding a required next operand outside the initial packet. Use the same eligible set for scoring as at inference. If the current read is unnecessary, the necessary block is masked, or the example does not have a reliable step order, omit that term and report the denominator and skip reasons. When both terms are present, average them per example. Add the mean over supervised examples to the mean answer-token loss on each batch using `λ=0.1` as a starting point; compare with `λ=0` on identical inputs. Use model-selected packets when computing the answer loss. Oracle packets belong in diagnosis, since supplying them during normal training can hide a failed first read.

Use final-answer supervision at the selected budget. Check earlier exits on held-out data; early and late rounds may learn different jobs, and making them all emit the same answer can work against depth generalization. Backpropagate through all rounds at pilot depths. If gains disappear beyond the trained range, measure hidden-state norms, update size and answer spoils before changing the cell. A damped or gated update is a separate ablation motivated by [recurrent stability studies](https://arxiv.org/abs/2605.26733). Improve stability only after establishing that additional rounds with correct evidence can help.

## Which capacity to add next

| Observation on held-out examples | Next experiment |
| --- | --- |
| The gold second read improves accuracy and the learned refresh does not. | Improve operand addressing first. Compare pooled summaries to one more summary per block at matched selector traffic, or train the retrieval loss. |
| Gold reads find the right operands but the model still cannot combine them. | Test a wider refiner against a private multi-slot workspace at a matched budget. This isolates reusable computation or working memory from retrieval. |
| Four rounds work, but eight frequently turn correct answers wrong. | Compare anchored or damped updates. Measure correct-to-wrong transitions rather than relying on confidence or latent convergence. |
| Two-stage reading works on two hops and fails only when the next operand becomes knowable later. | Test an additional bounded refresh at a fixed later round. Keep the same scratch and weights; charge each scan and measure the value of each extra read. |
| A static packet with equal exposure wins at equal cost. | Keep the static path. Extra adaptivity needs a better quality–cost trade-off, not just higher nominal reasoning depth. |

The [evaluation plan](capability-eval.md) makes the stronger-model target testable without crediting retrieval supervision, longer training, or a larger inference budget to the architecture itself.
