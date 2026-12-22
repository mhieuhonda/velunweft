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

**Capability track:** Can a smaller Velunweft beat a model with at least four times as many parameters on open-book reasoning at the same inference compute? The first extension tests a single packet refresh driven by the intermediate state. It gives the model a way to follow an operand it could not have named before its first read.

| Document | Contents |
| --- | --- |
| [Architecture](docs/architecture.md) | Forward pass, causal selection, training and cache invariants |
| [Serving and costs](docs/serving.md) | Prefill, decoding, memory accounting and the 32k example |
| [Prior work](docs/related-work.md) | Dense, MoE, looped depth, cache sharing and sparse retrieval |
| [Experiment plan](docs/experiments.md) | Controls, workloads, measurements and stop criteria |
| [Capability research](docs/capability.md) | Why fixed reads can limit depth; the state-conditioned refresh prototype |
| [Capability evaluation](docs/capability-eval.md) | Controlled tests against larger models, with inference and training budgets made explicit |

This repository contains the specification and experimental plan. There is no implementation, checkpoint, or benchmark result yet.
