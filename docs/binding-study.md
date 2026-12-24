# Can a bounded writer bind what its window cannot reach?

**Study 2 · 24 December 2026 · one seed per row**

Study 1 put each key next to its value, so a four-token window bound them by construction. This study pulls them apart.

## Task

```text
k0 t0 … k7 t7   <6 fillers>   t' v' … t" v"   FLAG kq
```

The first half ties keys to tags and the second ties tags to values, each in its own random order. The answer is the value whose tag belongs to `kq`. The two halves of a fact are at least nine tokens apart. The writer has two layers of window 4, a reach of six.

## Probe: the writer alone

The writer is trained with a label at each second-half value position: predict the key that shares its tag. There is no reader. Output is over the whole vocabulary, so chance is about 1%. Training uses 8 records, 5,000 steps, batch 64. "Curriculum" rows train on 2, then 4, then 8 records, 750 steps each for the first two.

Key accuracy in percent, by number of records at test time:

| Writer | State scalars | Curriculum | 2 | 4 | 8 | 12 | 16 | 24 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Window | 0 | yes | 0.9 | 1.1 | 1.1 | 1.1 | 1.2 | 1.1 |
| Full attention | grows with `T` | yes | 2.0 | 24.7 | 12.6 | 4.2 | 2.1 | 1.1 |
| Full attention | grows with `T` | no | 100.0 | 100.0 | 100.0 | 78.6 | 33.1 | 1.5 |
| Window + memory, 2 × 12 | 288 | yes | 100.0 | 98.7 | 81.5 | 55.1 | 36.3 | 18.7 |
| Window + memory, 4 × 12 | 576 | yes | 100.0 | 99.2 | 80.3 | 54.7 | 37.1 | 20.0 |
| Window + memory, 8 × 12 | 1,152 | yes | 100.0 | 100.0 | 98.5 | 90.6 | 78.1 | 55.3 |
| Window + memory, 8 × 12 | 1,152 | no | 100.0 | 100.0 | 99.0 | 94.3 | 85.4 | 64.9 |
| Window + memory, 4 × 24 | 2,304 | yes | 100.0 | 100.0 | 99.7 | 96.6 | 88.4 | 63.8 |

Memory sizes are heads × width; the state is heads × width².

- The window writer stays at chance. The memory writer does not, so the binding goes through `S`.
- At the training size of 8, the 1,152-scalar memory is within a point of full attention (99.0 against 100.0).
- More state helps from 576 to 1,152 scalars. Going from 288 to 576 made no difference here, so capacity is not simply proportional to state size.
- Past the training size the memory rows degrade more slowly than the full-attention row. All rows were trained at one final size, so this says what each learned, not what each could represent.

## End to end

The same writers with the reader of study 1: width 48, a token index, one remote block per round, a 1,500-step full-read warm-up, 4,000 steps, final answer only unless noted. Chance among the eight values is 12.5%.

| Row | Reads | Extra labels | 8 records | 12 records |
| --- | ---: | --- | ---: | ---: |
| `adjacent/window_r1` (control: key next to value) | 1 | none | 99.9 | |
| `split/window_r2_tag` | 2 | tag at first exit | 99.8 | 88.1 |
| `split/full_writer_r1` | 1 | none | 11.8 | 5.6 |
| `split/memory_r1` | 1 | none | 12.3 | 7.6 |
| `split/window_r1_bind_skip` (control) | 1 | writer binding label | 11.6 | 7.5 |
| `split/memory_r1_bind_skip` | 1 | writer binding label | 12.6 | 8.2 |

`split/window_r2_tag` reads the tag, then selects again and reads the value. It finds both blocks (100% and 99.8%). Rounding the bank and index to int8 leaves its accuracy at 99.8%, int4 gives 99.5%.

The one-read rows on split facts all fail, including the full-attention writer. The window-only control is expected to; the others are not. The control shows that answer-only training can teach a lookup when the key sits next to its value.

Two-step lookup without the intermediate label, the open question of study 1 (chain task, two reads, 6,000 steps):

| Row | One-step | Two-step |
| --- | ---: | ---: |
| `chain/no_label` | 100.0 | 3.0 |
| `chain/one_hop_first` (first 2,000 steps one-step only) | 100.0 | 3.0 |

Two-step answers stay at chance. Ordering the examples did not help.

## The failing link

`split/memory_r1_bind_skip` learns the writer's part. A ridge probe at the second-half value positions reads, in percent:

| From | Its own value | The key that shares its tag |
| --- | ---: | ---: |
| Writer state | 3.1 | 99.2 |
| Bank value `V` | 100.0 | 54.8 |
| Bank key `K` | 3.2 | 99.1 |

So the entry that answers the query has the key in `K` and the value in `V`. Giving the reader that entry's block directly (oracle read) still yields 16.1%. What does not get learned is the match between the reader's query for `kq` and a key that reached `K` through the memory and not as a literal token. The first half also contains a literal `kq`, which may draw the query; that has not been tested.

The full-attention row has not been probed the same way, and its failure may have a different cause.

## Two things that broke runs

**Growing the number of records.** Training on 2, then 4, then 8 records was meant to make binding easier. It did the opposite. `split/window_r2_tag` reaches 99.8% without it and 12.3% with it, and the full-attention writer in the probe goes from 100% to 12.6%. The memory rows were hardly affected (98.5 against 99.0). We have not found the cause. Affected end-to-end runs are kept in `results/writer/curriculum/`.

**A bank value made only from the writer state.** With the binding label and no direct token path, the writer state at a value position turned into the key and lost the value: a probe on `V` read it 3.8% of the time, and 3.6% when the label reused the output head. These runs also used the curriculum. Draft 0.2 adds the token's embedding to `V`.

## Limits

- One seed everywhere. Treat differences of a few points as noise.
- The probe trains with labels that language data does not provide.
- 40 tokens. Nothing here measures long context or speed.
- `chain/no_label_long_warm` and `chain/shared_step` have not been run.

## Reproduce

One CPU core. A row takes three to ten minutes.

```bash
python experiments/binding.py --seconds 280 --seeds 1    # rerun until "all done"
python experiments/writer.py --seconds 280 --seeds 1 \
    --rows adjacent/window_r1 split/window_r2_tag split/full_writer_r1 split/memory_r1 \
           split/window_r1_bind_skip split/memory_r1_bind_skip chain/no_label chain/one_hop_first
python experiments/probe_bank.py split/memory_r1_bind_skip
python experiments/summarize_writer.py
```

The curriculum end-to-end runs: add `--grow` and list the rows.
