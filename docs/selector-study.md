# Can the selector learn to find the block?

**Work in progress · 23 December 2026**

The v0.1 selector has no trainable weights and hard top-k passes no gradient through block IDs. This study asks what it learns anyway, and which training signals help, on a synthetic lookup task small enough to run on one CPU core.

## Setup

A sequence holds 19 key/value records, a flag and a query key (40 tokens, `S=4`). Records form two-step chains. One flag asks for one lookup (`a → b`), the other for two (`a → b → c`). The packet keeps the local region plus **one** of eight remote blocks, so a blind pick covers a given remote block 12.5% of the time.

All rows use a one-layer writer with a window of four tokens (except the `fullwriter` rows), a separate bank projection, a two-round reader of width 48, Muon, 6,000 steps and batch 64. Two things differ from the [v0.1 specification](architecture.md): a learned per-round vector is added to the state, and the first exit is supervised with the bridge value `b`. Without the bridge label the two-hop task did not leave chance in the pilot runs. No row here is v0.1 as specified.

## Results so far: one seed

Accuracy on 4,000 held-out sequences per hop count.

| Row | Reader and selector training | One hop | Two hops |
| --- | --- | ---: | ---: |
| `full_read` | Every bank entry visible | 100% | 99.4% |
| `oracle` | Gold block supplied | 100% | 98.4% |
| `mean_fixed` | Pooled keys, one selection, no gradient | 60.5% | 2.4% |
| `mean_resel` | Select again each round | 63.1% | 26.5% |
| `mean_resel_explore` | Plus one random block in training | 65.9% | 28.3% |
| `mean_resel_st` | Plus straight-through block bias | 4.0% | 2.3% |
| `mean_resel_st_center` | Same, mean over selected blocks removed | 74.5% | 33.5% |
| `mean_resel_distill` | Scores fitted to full-attention block mass | 77.0% | 34.7% |
| `warm_mean_fixed` | 2,000 full-read steps, then one selection | 65.7% | 13.1% |
| `warm_mean_resel` | 2,000 full-read steps, then reselect | 62.6% | 34.4% |
| `token_resel_st` | Separate per-token index, uncentred bias | 3.1% | 2.4% |

Raw histories and gold-block recall are in [results/selector](../results/selector/).

## Reading the table

These are single runs. Gaps of a few points between sparse rows mean nothing yet.

- **Selection is the bottleneck here.** The same reader is nearly exact when it receives the right block and loses a quarter of one-hop answers or more when it has to find it.
- **One selection cannot serve two lookups.** In `mean_fixed`, recall of the second gold block is 10.7%, at the level of a blind pick. Reselecting raises it to about 31%.
- **A block bias needs centring.** With `s - stopgrad(s)` added to the logits of selected blocks, the loss stayed at `ln 40` and recall fell back to chance. Our explanation, not yet tested on its own, is that early in training every selected block looks unhelpful, so all their scores are pushed down together and drag the query-key match with them. Removing the mean leaves only a ranking signal, and the run learned.

The block-score gradient used by that row is exact for the attention read: with block masses `P_B` and block value means `y_B`, `∂y/∂s_B = P_B (y_B − y)`.

## Optimizer note

With AdamW the oracle row stayed near the "pick any value in the packet" plateau for more than 13,000 steps. With Muon it reaches 98–100%. The plateau was a slow transition under one optimizer, not a property of sparse reads.

## Not run yet

- `warm_distill_resel`, `warm_token_resel`, `warm_token_fixed`
- `fullwriter_full_read`, `fullwriter_mean_fixed`, the closest rows to the v0.1 writer
- Seeds 1 and 2 for every row
- A cost model for a window-only writer with one bank, and the design note that would go with it

Resume with the command below until it prints `all done`. Finished rows are skipped.

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/selector.py --seconds 280
```
