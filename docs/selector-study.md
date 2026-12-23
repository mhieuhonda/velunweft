# Can the selector learn to find the block?

**Study 1 · 23 December 2026**

The v0.1 selector has no trainable weights and hard top-k passes no gradient through block IDs. This study asks what it learns anyway, and which training signals help, on a synthetic lookup task small enough to run on one CPU core.

## Setup

A sequence holds 19 key/value records, a flag and a query key (40 tokens, `S=4`). Records form two-step chains. One flag asks for one lookup (`a → b`), the other for two (`a → b → c`). The packet keeps the local region plus **one** of eight remote blocks, so a blind pick covers a given remote block 12.5% of the time.

All rows use a one-layer writer with a window of four tokens (except the `fullwriter` rows), a separate bank projection, a two-round reader of width 48, Muon, 6,000 steps and batch 64. Two things differ from the [v0.1 specification](architecture.md): a learned per-round vector is added to the state, and the first exit is supervised with the bridge value `b`. Without the bridge label the two-hop task did not leave chance in pilot runs. No row here is v0.1 as specified.

`mean` rows score a block with the average of its pre-RoPE keys, sharing Q and K with the reader. `token` rows give each position its own 16-dimensional index code and score a block by `logsumexp` over its tokens. `distill` fits block scores to the attention mass a full read would give each block. `warm` rows read the whole bank for the first 2,000 steps.

## Results

Accuracy and second-block recall in percent, range over seeds. The held-out set has 4,000 sequences per hop count. "Longer" evaluates the same weights on 25 records (52 tokens). Recall counts only gold blocks outside the local region.

| Row | Seeds | One hop | Two hops | Recall, 2nd block | One hop, longer | Two hops, longer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_read` | 3 | 100.0 | 99.0–99.5 | | 99.9–100.0 | 93.7–97.1 |
| `oracle` (gold block given) | 1 | 100.0 | 98.4 | 100.0 | 100.0 | 98.7 |
| `warm_token_resel` | 3 | 100.0 | 97.6–98.9 | 98.5–99.2 | 99.9–100.0 | 95.5–97.8 |
| `warm_token_fixed` | 3 | 100.0 | 19.7–21.9 | 8.0–8.3 | 100.0 | 13.9–15.9 |
| `token_resel_distill` | 3 | 99.9–100.0 | 55.5–94.9 | 65.6–95.8 | 99.9–100.0 | 54.6–93.3 |
| `token_resel_st` | 1 | 3.1 | 2.4 | 12.1 | 3.2 | 2.1 |
| `token_resel_st_center` | 3 | 3.0–3.8 | 2.2–3.1 | 11.5–13.1 | 2.6–4.0 | 2.2–2.5 |
| `mean_fixed` | 3 | 58.7–61.7 | 2.4–2.7 | 9.0–10.7 | 49.6–53.0 | 2.6–2.9 |
| `mean_resel` | 3 | 60.8–63.1 | 26.5–27.9 | 30.6–32.5 | 53.6–54.5 | 21.5–22.2 |
| `mean_resel_explore` | 1 | 66.0 | 28.3 | 33.0 | 57.6 | 21.7 |
| `mean_resel_st` | 1 | 4.0 | 2.3 | 12.6 | 2.9 | 2.2 |
| `mean_resel_st_center` | 3 | 67.2–74.5 | 32.0–33.8 | 33.7–37.7 | 59.5–66.9 | 24.1–27.6 |
| `mean_resel_distill` | 3 | 77.0–91.7 | 2.2–51.2 | 11.4–59.3 | 69.2–88.8 | 2.5–47.7 |
| `warm_mean_fixed` | 1 | 65.8 | 13.1 | 9.0 | 57.6 | 8.2 |
| `warm_mean_resel` | 1 | 62.6 | 34.4 | 34.0 | 55.5 | 25.0 |
| `warm_distill_resel` | 1 | 86.8 | 57.7 | 55.8 | 82.8 | 47.6 |
| `fullwriter_full_read` | 1 | 99.8 | 75.9 | | 99.5 | 70.8 |
| `fullwriter_mean_fixed` | 1 | 15.1 | 1.1 | 10.3 | 10.8 | 0.5 |

Raw histories are in [results/selector](../results/selector/). `python experiments/summarize.py` rebuilds the table.

## What the runs support

**A second lookup needs a second selection.** `warm_token_fixed` finds the first block every time and still answers about one two-hop query in five. The second record is local in 3 of 19 cases; the rest of the score comes from the chosen block holding both records. Selecting again each round, with everything else unchanged, gives 97.6–98.9%.

**A pooled key is a weak address here.** A four-token block holds two records. Mean-key rows stay far behind the oracle even after a full-read warm-up. A per-token code, at a somewhat larger index size (64 scalars per block against 48), comes close to the full read. This is the DSA indexer idea applied at block granularity inside the loop, not a new indexer.

**Warm-up buys reliability.** With distillation from the first step, the token index reached 94.9% on one seed and about 56% on two. With 2,000 full-read steps first, all three seeds exceed 97%.

**The straight-through bias is not a usable signal.** Adding `s - stopgrad(s)` to the logits of selected blocks left the loss at `ln 40`. Subtracting the mean score of the selected blocks rescued the shared-key selector, where the reader also trains Q and K, but not the separate index, whose only signal is that bias. The gradient itself is exact for the attention read, `∂y/∂s_B = P_B (y_B − y)`. It only reports on blocks already in the packet.

**Optimizer can look like architecture.** In pilot runs with AdamW the oracle reader sat near the "pick any value in the packet" plateau for over 13,000 steps. With Muon it reaches 98–100%.

## What they do not support

- Keys and values are adjacent, so a window of four tokens is enough to bind them **by construction**. The study says nothing about whether a local writer can carry what a language model needs.
- Every row uses the bridge label. Whether selection and composition can be learned without it is open.
- 40 tokens and 10 blocks is far from long context. Index scan cost and recall at thousands of blocks are untested.
- Distillation here does not detach the index inputs from the model, unlike DSA. This may explain part of the spread in `mean_resel_distill`.
- Rows with one seed are screening runs. The packet is applied as a mask; no latency was measured.

## Reproduce

One CPU core is enough. A run takes two to four minutes.

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/selector.py --seconds 280     # rerun until "all done"
python experiments/summarize.py
```

The default command runs three seeds of every row. The published single-seed rows used `--seeds 1`.
