# G3 lab pilot: weighted estimates (decision A17)

FP16's 200 logged answers on development tasks (193 correct), weighted to each target by that target's exact rescoring (A3). SNIS is the main estimate (A10); IS is shown next to it. 95% intervals: normal for SNIS (Eq. 3.6) and IS, Wilson for live success. Nothing is clipped. One batch per format: these are pilot numbers, not a test.

**Read the intervals as too narrow.** Tasks are drawn with replacement, so the 200 episodes cover only 40 distinct tasks and 45 distinct (task, answer) pairs, and the 7 failures come from 2 task(s): multiple_47, simple_python_61. Every interval here treats episodes as independent, which they are not.

## Estimates against live success

| target | SNIS from FP16 logs | IS from FP16 logs | live success (own runs) | unweighted FP16 | SNIS − live |
|---|---|---|---|---|---|
| FP16 | 0.965 [0.939, 0.991] | 0.965 [0.939, 0.991] | 0.965 [0.930, 0.983] (193/200) | 0.965 | +0.000 |
| Q8_0 | 0.966 [0.941, 0.991] | 0.965 [0.938, 0.992] | 0.930 [0.863, 0.966] (93/100) | 0.965 | +0.036 |
| Q6_K | 0.967 [0.942, 0.991] | 0.967 [0.935, 0.999] | 0.920 [0.850, 0.959] (92/100) | 0.965 | +0.047 |
| Q4_K_S | 0.966 [0.941, 0.991] | 0.922 [0.885, 0.960] | 0.950 [0.888, 0.978] (95/100) | 0.965 | +0.016 |

The FP16 row is the placebo: its weights are all exactly 1, so SNIS and IS must equal FP16's own success rate. They do (checked by the script).

The live runs drew their tasks separately from FP16's log (tasks are drawn with replacement), so a gap between SNIS and live success includes task-sampling noise from both arms, not only estimator error.

## Weight diagnostics

| target | n | mean raw weight [95%] | ESS | ESS / n | q_max | min log w | max log w |
|---|---|---|---|---|---|---|---|
| FP16 | 200 | 1.000 [1.000, 1.000] | 200.0 | 1.000 | 0.0050 | 0.000 | 0.000 |
| Q8_0 | 200 | 1.000 [0.991, 1.008] | 199.2 | 0.996 | 0.0069 | -0.270 | 0.319 |
| Q6_K | 200 | 1.000 [0.981, 1.019] | 196.3 | 0.982 | 0.0098 | -0.455 | 0.673 |
| Q4_K_S | 200 | 0.955 [0.926, 0.984] | 191.1 | 0.955 | 0.0080 | -3.618 | 0.423 |

Mean raw weight should be near 1; well below 1 would mean the target writes answers FP16 never logged. ESS is how many equally weighted answers the batch is worth; q_max is the largest single answer's share of the total weight.

## Sources

| run | file | sha256 (first 12) | code commit | dirty |
|---|---|---|---|---|
| g3lab-gen-fp16 | trajectories.jsonl | 31a8fcdeea8f | 75b34131 | True |
| g3lab-exact-fp16-on-fp16 | scores.jsonl | 4bcacaf38bd2 | 75b34131 | True |
| g3lab-exact-q8_0-on-fp16 | scores.jsonl | 63aac78bda4f | 75b34131 | True |
| g3lab-gen-q8_0 | trajectories.jsonl | 730c81ad6a1e | 75b34131 | True |
| g3lab-exact-q6_k-on-fp16 | scores.jsonl | 520823a4ffd9 | 75b34131 | True |
| g3lab-gen-q6_k | trajectories.jsonl | 9a0dcb81d5ec | 75b34131 | True |
| g3lab-exact-q4_k_s-on-fp16 | scores.jsonl | 1b19706da796 | 75b34131 | True |
| g3lab-gen-q4_k_s | trajectories.jsonl | 07e30ca2e414 | 75b34131 | True |

Runs marked dirty had result files, not code, uncommitted on the lab PC (see docs/STATUS.md, G3 lab pilot).
