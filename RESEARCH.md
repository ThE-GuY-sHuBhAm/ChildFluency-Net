# Vaani research findings

[Vaani Web v1.1](README.md) supports listening and review. The live detector flags four-second windows. The later event detectors try to assign a type and a start and end time to each individual event. Their metrics have different units and cannot be compared directly.

## v1.1 selection

The [four-model comparison](README.md#why-m9-guarded) uses the first 31.56–60 seconds of 23 recordings from [Project Boli](https://github.com/projectboli/Project_Boli_Dataset/tree/797ce2f3132b8cb9cc17ff12b3d0e9d977a2f432). A target annotation needed 80 ms of overlap with a window. The benchmark has been used in earlier milestones. This is a retrospective selection exercise with repeated speakers and overlapping windows. It is unsuitable as an independent clinical validation.

All candidates used identical four-second inputs at a two-second stride and a common signal filter. The two INT8 candidates shared byte-identical encoder stages during evaluation and used their own heads and thresholds (0.50 and approximately 0.696). M6 used its stored bands. M9 used its original guarded rule. We verified v1.1 decisions and sound repetition flags against the offline reference for all 538 usable windows. No thresholds were fit on these recordings.

| Candidate | First three-window batch | Peak process RSS after first batch | Ten batches, 29 windows |
| --- | ---: | ---: | ---: |
| v1.0 INT8 | 56.10 s | 182.3 MiB | 599.39 s |
| B+ speaker-balanced | 53.09 s | 183.1 MiB | First batch only |
| M6 Combined | 0.39 s | 86.3 MiB | 2.90 s |
| M9 Guarded | 5.09 s | 167.4 MiB | 51.10 s |

These are single local Linux Docker runs capped at 0.1 CPU and 512 MiB with synthetic input, one inference thread and read-only mounts. Timing begins after initialization. The INT8 runtimes reload network sections per batch. File access and machine load affect these numbers. The separate v1.1 API test processed a full synthetic minute in 81.5 seconds including rate limiting and peaked at 264.8 MiB of container memory. These measurements do not predict hosted response times.

### Boundaries and patterns

Of 93 shared two-second spans between consecutive highlighted windows, 47 overlapped an annotated event by at least 80 ms. Replay controls therefore describe only the common audio. They do not claim a precise onset or end.

In the original 540-window evaluation, 16 of 29 sound repetition cues matched a label. The detector missed 74 labeled windows. Only 15 of 84 prolongation cues and 21 of 146 block cues matched. Research offers an optional experimental repetition cue and separate manual notes for all three patterns. The Personal view and Gemini receive no subtype labels. No event count is reported.

## v1.0 Web model

The earlier serving path used a quantized copy of the epoch 24 checkpoint. The [INT8 runtime](src/api/int8.py) runs the acoustic network on CPU with six fixed linguistic inputs. The browser groups the results on a recording timeline. No transcription or event classification is needed for this path.

The offline comparison used the same 638 four-second validation windows from four held-out speakers, fixed inputs of 0.5 and a decision threshold of 0.50. The 567 positive windows account for almost 89% of this set. The high positive share makes accuracy and F1 alone poor guides to false alarms.

| Window metric | Original FP32 | Web INT8 |
| --- | ---: | ---: |
| Positive windows highlighted | 539 / 567 | 514 / 567 |
| Negative windows highlighted | 42 / 71 | 41 / 71 |
| Precision | 92.77% | 92.61% |
| Recall | 95.06% | 90.65% |
| Specificity | 40.85% | 42.25% |
| F1 | 93.90% | 91.62% |

Quantization reduced the stored artifact from 1,270,472,251 to 362,955,097 bytes. The two versions differed on 30 decisions. The INT8 version missed 53 positives and flagged 41 negatives. A highlight needs listening review, and an unmarked clip can still contain stuttering. The sample is too small to establish performance on new speakers.

## Offline experiments

Early experiments examined quantization, smaller networks, speaker variation and uncertain predictions. Later work shifted to distinguishing natural pauses from blocks and estimating the timing of repetitions, prolongations and blocks. The following comparison covers a single repeated benchmark of 12 sections from two additional Queen’s UCLASS speakers. The set contains 131 repetitions and 20 prolongations. The approximate word-aligned labels omit blocks.

Each suggestion can match at most one same-type reference interval. A match requires overlap of at least 30% of the union of the two intervals. Precision measures how many suggestions matched. Recall measures how many reference events were found.

| Offline model | Suggestions | Matched / 151 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M15 | 36 | 15 | 41.7% | 9.9% | 16.0% |
| M16 | 30 | 15 | 50.0% | 9.9% | 16.6% |
| M17 | 46 | 24 | 52.2% | 15.9% | 24.4% |
| M17 Wide | 61 | 24 | 39.3% | 15.9% | 22.6% |
| M18 | 86 | 27 | 31.4% | 17.9% | 22.8% |
| M18 Focus | 70 | 27 | 38.6% | 17.9% | 24.4% |

M17 remains the offline reference. M18 Focus matched three more labels than M17 but added 21 unmatched suggestions. Both matched only four of 78 repetitions shorter than 300 ms. On a separate small Boli sample, neither matched any of nine clean reference events. These results explain why the web app reports highlighted clips and excludes exact stutter counts.

## Limits and future evaluation

These are historical comparisons. Repeated evaluation, small speaker groups, possible exposure in earlier classification work and different annotation conventions limit generalization. The additional eight-speaker review queue has no completed independent validation at release. A future evaluation needs independent human annotations, resolution of disagreements and a locked benchmark covering both timing and false alarms.

The repository includes the [training code](src/models/) and [web API](src/api/). The private evaluation sets, raw predictions, experimental detectors and trained weights are excluded. The aggregate numbers above cannot be reproduced from the public checkout alone.
