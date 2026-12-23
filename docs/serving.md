# Serving and cost model

The distinction worth measuring is between bytes kept for the next token, bytes staged for this prediction, and bytes moved on every round. Sharing the first two does not guarantee that a kernel reads from HBM only once.

## Prefill and decode

- **Prefill:** Run the stem over the prompt and build the completed-block summaries. Run selection, refinement and the vocabulary head only for positions that need logits. For ordinary continuation this is the final prompt position. Log-probability scoring and teacher-forced training usually need every position, so they do not get this saving. The full-attention stem still has quadratic prefill arithmetic.
- **Decode:** Append the current token's stem K/V and update its block accumulator. At `R>0`, rank candidate summaries, gather a packet once, then run the tied block `R` times. Drop the packet after emitting logits. Sequence history and prefix-sharing keys can be independent of the request's budget; sampled outputs and cached logits cannot be shared across budgets on that basis.
- **Batching:** The reference path uses one fixed packet capacity and budget per batch. With heterogeneous budgets, bucket active rows by budget or compare against a masked loop. Measure idle work, fragmentation and gather bandwidth before adopting a scheduler. There is no expert-parallel all-to-all; ordinary tensor and data parallel communication still applies.

Start with an explicit gather and a standard attention operator, using a paged or contiguous stem cache as appropriate. Compare against indexed attention that keeps a list of page offsets instead of copying the K/V. A staged packet can improve locality or simply create another read and write; a packet shared across rounds by the program need not fit in on-chip memory. Profile before attempting fusion. Cap the number of gathered prediction rows in any one prefill or training chunk; materializing all packets at once can erase memory savings.

## Decode accounting

Let `T` include the current token, `d` be model width, `d_kv = H_kv × d_head`, `m_s` and `m_r` be the feed-forward widths, and `b` be bytes per cache scalar. `M` is packet capacity; a shape-static kernel can pay for all `M` slots.

| Quantity | v0.1 expression |
| --- | --- |
| Persistent stem KV, per sequence | `2 L_s T d_kv b` bytes |
| Completed block summaries | `floor(T/S) d_kv b` bytes |
| Running summary accumulator | `4 d_kv` bytes, plus a counter |
| Materialized packet, per active row | `2 M d_kv b` bytes, plus indices and masks |
| Selector score arithmetic, `R>0` | `O(T d_kv / S)`, plus top-`k` reduction |
| Stem attention products, per prediction | approximately `4 L_s T d` FLOPs |
| Refiner attention products, per prediction | at most `4 R M d` FLOPs for dense packet attention |
| Stem projection and FFN weight matrices | `L_s (2d² + 2d d_kv + 3d m_s)` parameters |
| Refiner projection and FFN weight matrices | `2d² + 3d m_r` parameters |

The attention estimates count two FLOPs per multiply-add for QK and the attention-weighted sum of V, excluding softmax and masks. For each applied weight matrix, charge roughly two FLOPs per parameter per token in the forward pass; count the refiner matrices `R` times. Add the vocabulary projection, norms, activations, RoPE, gather and scheduling costs separately. Training includes backward compute and unrolled activations; neither is captured by the persistent KV formula. Memory totals also exclude allocator reservation, KV paging overhead, temporary buffers and weights.

The stem cache grows linearly with context length. The selector scans all eligible blocks and is also linear in context at decode, though on a coarser index. Across all positions its scan is quadratic in prefill length divided by block size. The advertised bound is on **extra attention per refinement round**, not on total token latency or total context memory.

## Worked example at 32k

Use the [reference configuration](architecture.md#5-reference-configuration-and-training), `T=32,768`, BF16 KV and `R=4`. This is accounting for a proposed model, without measured performance.

- Persistent stem KV is **4 KiB/token**, or **128 MiB** at this length. Completed-block summaries add **256 KiB**. The materialized 256-position packet needs **256 KiB per active row** before padding metadata and scratch.
- Four full-context read-only refinement rounds on the same stem would do about **403 MFLOPs** of attention products per prediction. Four packet rounds do about **3.15 MFLOPs** for those products. Both still pay about **403 MFLOPs** for stem attention and **37.75 MFLOPs** for the refiner's linear layers alone, before counting the other linear layers, selection and softmax.
- The stem and refiner matrices total about **29.88M** parameters. The tied vocabulary matrix adds **25.17M**, for about **55.05M** plus normalization weights. Increasing `R` does not create parameters, but four rounds apply the shared matrices four times.

The 128× ratio between the two refinement attention terms is deliberately narrow. It is not a wall-clock speedup. At short context the selector, gather and extra kernel launches may cost more than the attention they replace. At high concurrency, packet scratch and a larger stem could dominate peak memory. Both effects belong in the benchmark.

The 128 MiB stem read above is the larger cost. A [candidate with a local writer](local-writer.md) removes it at the price of a much narrower context per bank entry; `tools/cost_model.py` reproduces both sets of numbers.
