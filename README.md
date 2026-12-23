# Velunweft

*Research draft 0.1 · December 2026*

Velunweft is a proposed language-model architecture for making extra inference depth cheap at long context. A short causal Transformer writes the persistent key–value cache. At each prediction, the model selects recent tokens and a few older blocks from that cache. A shared block can then refine the prediction several times, querying the same small set of keys and values with a different query at each step.

```text
tokens ──► causal stem ──► persistent KV and block summaries
                │                             │
                │                     select once per prediction
                ▼                             ▼
          initial state ──► shared refinement block ◄── fixed KV packet
                                     │
                               repeat R times
                                     │
                                     ▼
                              next-token logits
```

The design separates two jobs: maintaining a useful history and spending more compute on the current prediction. For the same token prefix, increasing the refinement budget leaves the persistent cache unchanged. The stem still reads the full prefix; only the extra rounds are bounded by the packet size. Velunweft uses dense weights throughout and has no expert dispatch. It spends extra sequential compute instead of activating more parameter capacity.

**The first question:** How much of the quality gain from a full-context loop survives if every round sees the same small selection? With a fixed packet, later rounds can combine evidence differently but cannot retrieve a block the first selection missed.

**Capability track:** What kinds of reasoning benefit from additional depth, and when do they need another read of the prefix? The first extension tests a single packet refresh driven by the intermediate state so the model can look for an operand it could not have named before its first read.

| Document | Contents |
| --- | --- |
| [Architecture](docs/architecture.md) | Forward pass, causal selection, training and cache invariants |
| [Serving and costs](docs/serving.md) | Prefill, decoding, memory accounting and the 32k example |
| [Prior work](docs/related-work.md) | Dense, MoE, looped depth, cache sharing and sparse retrieval |
| [Experiment plan](docs/experiments.md) | Controls, workloads, measurements and stop criteria |
| [Capability research](docs/capability.md) | Why fixed reads can limit depth; the state-conditioned refresh prototype |
| [Capability evaluation](docs/capability-eval.md) | Controls for retrieval, composition and the cost of additional depth |
| [Packet audit](docs/packet-audit.md) | Exact omitted-attention analysis, recurrent error and a head-aware selection experiment |
| [Selector study](docs/selector-study.md) | Study 1: which training signals let block selection be learned on synthetic lookup |
| [Local writer](docs/local-writer.md) | Candidate v0.2: window stem, per-token index, reselect each round, cost accounting |

**Status.** This repository contains the specification, a small JAX study implementation and one study on synthetic lookup. It applies the packet as a mask, so it saves no compute. There is no language-model checkpoint or serving benchmark.

**First result.** On a 40-token two-step lookup, a per-token index that selects again each round, after a full-read warm-up, comes close to the full read (97.6–98.9% against 99.0–99.5%, three seeds) while reading one remote block of eight. The same index with a fixed packet reaches 20–22%. These runs use an intermediate label and a task where a local writer suffices by construction; see the [study](docs/selector-study.md) for limits.
