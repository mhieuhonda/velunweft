# Candidate v0.2: local writer, token index, reselect

**Design note · 23 December 2026 · not validated on language**

*Followed by [draft 0.2](v0.2.md), which keeps this layout and adds a fixed-size memory to the writer. Test 1 below was run as [study 2](binding-study.md).*

[The serving worked example](serving.md#worked-example-at-32k) shows where v0.1 spends its decode traffic. At 32k the full-attention stem reads 128 MiB of KV per generated token. The packet that the design bounds is 256 KiB. Cheaper refinement cannot pay back while the writer reads everything.

This note moves all long-range reading into the loop.

```text
tokens ──► sliding-window stem ──► bank K/V + index code per token
                  │                          │
                  ▼                          │  select again every round
            initial state ──► tied reader ◄──┘
```

## Changes from v0.1

| Part | v0.1 | Candidate |
| --- | --- | --- |
| Stem attention | Full causal | Sliding window `w` |
| Refinement memory | Last stem block's KV | One bank projected from the final stem state |
| Persistent KV | All `L_s` layers, full length | One bank, plus `L_s` window rings of fixed size |
| Selector | Pooled keys, once | Index code per token, block `logsumexp`, every round |
| Round identity | None | Learned vector added to the state |
| Selector training | None | Full-read warm-up, then fit to full-read block mass |

The window-stem-to-global-bank pattern is YOCO's, and DeepSeek-V4.1-Flash uses a causal encoder with a global KV and reindexing. The indexer follows DSA. What is specific here is that the writer has **no** global attention layer and the only global reader is a tied, token-local loop. See [prior work](related-work.md).

Prefix causality and budget-independent history still hold: bank and index are written by the stem alone.

## The constraint this creates

A bank entry sees at most `L_s (w − 1)` earlier positions. With `L_s=4`, `w=512` that is 2,044. Any relation between facts farther apart than that has to be composed by the reader, one read at a time, inside its round budget. This is the main way the design can fail.

## Accounting

Output of `python tools/cost_model.py`: reference widths, BF16 KV, `R=4`, `w=512`, a 32-byte int8 index code per token. Every round is charged for its own reads. These are formulas, not measurements; `w` and the int8 code are untested choices.

| `T` | Design | Kept per sequence | Read per token | MFLOP per token |
| ---: | --- | ---: | ---: | ---: |
| 32,768 | v0.1, fixed packet | 128.2 MiB | 129.2 MiB | 545 |
| 32,768 | Local writer, block means | 34.2 MiB | 4.0 MiB | 150 |
| 32,768 | Local writer, token index | 35.0 MiB | 7.0 MiB | 158 |
| 1,048,576 | v0.1, fixed packet | 4.01 GiB | 4.01 GiB | 13,035 |
| 1,048,576 | Local writer, block means | 1.01 GiB | 35.0 MiB | 183 |
| 1,048,576 | Local writer, token index | 1.03 GiB | 131.0 MiB | 418 |

The token index scan is linear in `T` and repeats every round. Around 32k it is affordable; at 1M it dominates and needs a two-level index. Block means are cheaper to scan and were much worse at finding records in [study 1](selector-study.md). Prefill attention becomes linear in `T` instead of quadratic.

## Tests to run next, in order

1. **Gap beyond the receptive field.** Separate a key from its value by more than `L_s (w − 1)` with distractors. The bank cannot bind them; measure whether extra rounds can.
2. **No bridge label.** Repeat the token-index rows with the final answer only.
3. **Longer banks.** 10² to 10⁴ blocks: recall, then scan cost, then a two-level index.
4. **Small language model.** Window writer with full read against full writer with full read, then add selection. Stop here if the first comparison already loses more than the margin fixed in the [experiment plan](experiments.md).

Items 1 and 4 can each end this direction.
