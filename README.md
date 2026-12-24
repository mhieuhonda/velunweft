# Velunweft

*Research draft 0.2 · December 2026*

Velunweft is a proposed language-model architecture for making extra inference depth cheap at long context. A writer turns each token into one bank entry and never attends to the whole past: it has a sliding window and one layer with a fixed-size delta-rule memory. A tied reader then refines the prediction over several rounds, selecting a few blocks of the bank again in each round.

```text
tokens ──► window attention + fixed-size memory ──► bank K/V, index code per token
                          │                                     │
                          ▼                                     │  select again every round
                    initial state ──► shared refinement block ◄─┘
                                               │
                                         repeat R times
                                               │
                                               ▼
                                        next-token logits
```

[Draft 0.2](docs/v0.2.md) is this design. Draft 0.1 used a full-attention stem and selected a fixed packet once; it remains the reference that the [architecture](docs/architecture.md) and [serving](docs/serving.md) documents describe.

The design separates two jobs: maintaining a useful history and spending more compute on the current prediction. For the same token prefix, changing the refinement budget leaves everything the writer stored unchanged. Velunweft uses dense weights throughout and has no expert dispatch.

**The open question:** can a writer without global attention prepare bank entries that the reader learns to use? On a synthetic task the fixed-size memory binds facts that a window cannot, and a reader can use them in one read when training is told where to bind and where to look. From the answer alone it does not yet learn to.

| Document | Contents |
| --- | --- |
| [Draft 0.2](docs/v0.2.md) | Writer memory, bank, reselecting reader, cost accounting, what is shown and what is not |
| [Binding study](docs/binding-study.md) | Study 2: what a bounded writer can bind, and where the reader fails |
| [Architecture](docs/architecture.md) | Draft 0.1: forward pass, causal selection, training and cache invariants |
| [Serving and costs](docs/serving.md) | Prefill, decoding, memory accounting and the 32k example |
| [Prior work](docs/related-work.md) | Dense, MoE, looped depth, cache sharing and sparse retrieval |
| [Experiment plan](docs/experiments.md) | Controls, workloads, measurements and stop criteria |
| [Capability research](docs/capability.md) | Why fixed reads can limit depth; the state-conditioned refresh prototype |
| [Capability evaluation](docs/capability-eval.md) | Controls for retrieval, composition and the cost of additional depth |
| [Packet audit](docs/packet-audit.md) | Exact omitted-attention analysis, recurrent error and a head-aware selection experiment |
| [Selector study](docs/selector-study.md) | Study 1: which training signals let block selection be learned on synthetic lookup |
| [Local writer](docs/local-writer.md) | The window-stem candidate that led to draft 0.2 |

**Status.** This repository contains the specification, a small JAX study implementation and two studies on synthetic lookup. The code applies selection as a mask, so it saves no compute. There is no language-model checkpoint or serving benchmark.

**Results so far.** Study 1 (40 tokens, three seeds): a per-token index that selects again each round comes close to a full read (97.6–98.9% against 99.0–99.5%) while reading one remote block of eight, and a fixed selection reaches 20–22%. Study 2 (one seed): with direct labels, a window writer with 1,152 scalars of memory binds facts 9 or more tokens apart at 99% where the window alone stays at chance; end to end, one read answers split facts at 99.7% with writer and read labels and stays at chance without them; a two-read reader with an intermediate label composes them at 99.8%. See the [limits of study 2](docs/binding-study.md#limits).
