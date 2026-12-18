# G3 pilot report: `configs/labpc_7b.yaml`

## G3 checklist

| criterion | met |
|---|---|
| G2: FP16 self-rescoring within tolerance in the study's mode (exact) | yes |
| successes and failures in every format | yes |
| Q8 and Q4 scoring runs exist | yes |
| log-ratio spread figure | yes |
| no non-finite log probabilities | yes |
| cloud spend under $15 | check the provider's bill |

## Runs

| run | kind | format | episodes | non-finite | commit | dirty | device |
|---|---|---|---|---|---|---|---|
| g3lab-gen-fp16 | generate | FP16 | 200 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-gen-q8_0 | generate | Q8_0 | 100 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-gen-q6_k | generate | Q6_K | 100 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-gen-q4_k_s | generate | Q4_K_S | 100 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-score-fp16-on-fp16 | score | FP16 | 200 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-score-q8_0-on-fp16 | score | Q8_0 | 200 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-score-q6_k-on-fp16 | score | Q6_K | 200 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-score-q4_k_s-on-fp16 | score | Q4_K_S | 200 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-self-q8_0 | score | Q8_0 | 50 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-self-q6_k | score | Q6_K | 50 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-self-q4_k_s | score | Q4_K_S | 50 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-score-q4_k_s-on-fp16-exact | score | Q4_K_S | 50 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-self-exact-fp16 | score | FP16 | 50 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-self-exact-q4_k_s | score | Q4_K_S | 50 | 0 | 48642ab3 | False | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |

## Live success by format (development tasks)

Episodes draw tasks with replacement, so the interval ignores task clustering. It is a pilot sanity check, not a result.

| format | n | successes | success rate | Wilson lo | Wilson hi | missed call | out-of-list | schema-invalid | mean tokens | hit cap |
|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | 200 | 193 | 0.965 | 0.93 | 0.983 | 0 | 0 | 0 | 39.2 | 0 |
| Q8_0 | 100 | 93 | 0.93 | 0.863 | 0.966 | 0.01 | 0 | 0 | 38.2 | 0 |
| Q6_K | 100 | 92 | 0.92 | 0.85 | 0.959 | 0 | 0 | 0 | 40.4 | 0 |
| Q4_K_S | 100 | 95 | 0.95 | 0.888 | 0.978 | 0.01 | 0 | 0.01 | 38.4 | 0 |

## Log-weight spread on FP16's logs (batched rescoring)

log w = sum of target log probabilities minus FP16's logged ones. The FP16 row is the placebo (A11): arithmetic noise only.

| target | episodes | mean log w | sd log w | median | min | max | share |log w| > 1 | per-token sd |
|---|---|---|---|---|---|---|---|---|
| FP16 | 200 | -0.00442 | 0.0474 | -1.67e-05 | -0.268 | 0.227 | 0 | 0.00759 |
| Q8_0 | 200 | 0.0015 | 0.0459 | 1.55e-05 | -0.227 | 0.193 | 0 | 0.00736 |
| Q6_K | 200 | -0.00361 | 0.0996 | -1.42e-05 | -0.42 | 0.513 | 0 | 0.0161 |
| Q4_K_S | 200 | -0.125 | 0.591 | -0.00244 | -3.88 | 0.156 | 0.05 | 0.0963 |

## Decision A3: self drift against real spread

| format | episodes | self-drift sd | real spread sd | ratio | < 0.1? |
|---|---|---|---|---|---|
| FP16 | 200 | 0.0474 | 0.0459 | 1.03 | FAIL |
| Q8_0 | 50 | 0.082 | 0.0459 | 1.79 | FAIL |
| Q6_K | 50 | 0.136 | 0.0996 | 1.37 | FAIL |
| Q4_K_S | 50 | 0.0885 | 0.591 | 0.15 | FAIL |

**Switch the study to exact rescoring** (decision A3).

Reading used for the FP16 row: its self drift is compared with the smallest quantized spread. Decisions.md does not say which spread FP16 is compared with; this is the strictest choice and is open to correction.

## G2: self-rescoring tolerance

Each row: a format rescores its own logged tokens. The difference should be zero in exact arithmetic. G2 needs FP16 within the tolerance in the mode the study uses.

| format | mode | episodes | max per-token |diff| | max episode |diff| | within 0.0001 / 0.01? |
|---|---|---|---|---|---|
| FP16 | batched | 200 | 0.267 | 0.268 | FAIL |
| Q8_0 | batched | 50 | 0.364 | 0.364 | FAIL |
| Q6_K | batched | 50 | 0.641 | 0.64 | FAIL |
| Q4_K_S | batched | 50 | 0.526 | 0.526 | FAIL |
| FP16 | exact | 50 | 0 | 0 | pass |
| Q4_K_S | exact | 50 | 0 | 0 | pass |

## Finding 1 on this hardware: exact vs batched rescoring

| format | episodes | max per-token |exact - batched| | sd of episode difference | exact s/episode | batched s/episode | exact / batched time |
|---|---|---|---|---|---|---|
| Q4_K_S | 50 | 0.284 | 0.08 | 3.18 | 2.66 | 1.2 |
| FP16 | 50 | 0.267 | 0.0668 | 29.7 | 12.1 | 2.46 |
| Q4_K_S | 50 | 0.526 | 0.0885 | 3.48 | 2.91 | 1.19 |

## Throughput (input to gate G4)

Single-sequence timing (decision A4). Prefill time includes the first sample. Model loading is reported separately (proposal 3.5).

| run | format | episodes | s/episode | prefill s/episode | decode tok/s | prompt or scored tok/s | episodes per hour | load s |
|---|---|---|---|---|---|---|---|---|
| g3lab-gen-fp16 | FP16 | 200 | 30.8 | 11.2 | 2.01 | 32.1 | 117 | 1.15 |
| g3lab-gen-q8_0 | Q8_0 | 100 | 9.47 | 3.33 | 6.22 | 111 | 380 | 18.7 |
| g3lab-gen-q6_k | Q6_K | 100 | 6.01 | 2.86 | 12.8 | 131 | 599 | 13.7 |
| g3lab-gen-q4_k_s | Q4_K_S | 100 | 3.4 | 2.53 | 43.8 | 145 | 1.06e+03 | 10.3 |
| g3lab-score-fp16-on-fp16 | FP16 | 200 | 12.2 | n/a | n/a | 32.9 | 296 | 1.21 |
| g3lab-score-q8_0-on-fp16 | Q8_0 | 200 | 3.53 | n/a | n/a | 113 | 1.02e+03 | 1.27 |
| g3lab-score-q6_k-on-fp16 | Q6_K | 200 | 3.06 | n/a | n/a | 131 | 1.18e+03 | 1.13 |
| g3lab-score-q4_k_s-on-fp16 | Q4_K_S | 200 | 2.79 | n/a | n/a | 143 | 1.29e+03 | 10.3 |
| g3lab-self-q8_0 | Q8_0 | 50 | 3.57 | n/a | n/a | 116 | 1.01e+03 | 1.23 |
| g3lab-self-q6_k | Q6_K | 50 | 3.07 | n/a | n/a | 131 | 1.17e+03 | 1.15 |
| g3lab-self-q4_k_s | Q4_K_S | 50 | 2.91 | n/a | n/a | 144 | 1.24e+03 | 10.1 |
| g3lab-score-q4_k_s-on-fp16-exact | Q4_K_S | 50 | 3.18 | n/a | n/a | 119 | 1.13e+03 | 1.07 |
| g3lab-self-exact-fp16 | FP16 | 50 | 29.7 | n/a | n/a | 12.8 | 121 | 36.2 |
| g3lab-self-exact-q4_k_s | Q4_K_S | 50 | 3.48 | n/a | n/a | 121 | 1.04e+03 | 1.09 |

## Figure

![spread](spread.png)

