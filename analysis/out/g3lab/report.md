# G3 pilot report: `configs/labpc_7b_exact.yaml`

## G3 checklist

| criterion | met |
|---|---|
| G2: FP16 self-rescoring within tolerance in the study's mode (batched) | no |
| successes and failures in every format | yes |
| Q8 and Q4 scoring runs exist | yes |
| log-ratio spread figure | yes |
| no non-finite log probabilities | yes |
| cloud spend under $15 | check the provider's bill |

## Runs

| run | kind | format | episodes | non-finite | commit | dirty | device |
|---|---|---|---|---|---|---|---|
| g3lab-gen-fp16 | generate | FP16 | 200 | 0 | 75b34131 | True | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-gen-q8_0 | generate | Q8_0 | 100 | 0 | 75b34131 | True | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-gen-q6_k | generate | Q6_K | 100 | 0 | 75b34131 | True | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-gen-q4_k_s | generate | Q4_K_S | 100 | 0 | 75b34131 | True | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-exact-fp16-on-fp16 | score | FP16 | 200 | 0 | 75b34131 | True | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-exact-q8_0-on-fp16 | score | Q8_0 | 200 | 0 | 75b34131 | True | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-exact-q6_k-on-fp16 | score | Q6_K | 200 | 0 | 75b34131 | True | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |
| g3lab-exact-q4_k_s-on-fp16 | score | Q4_K_S | 200 | 0 | 75b34131 | True | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 591.86 |

## Live success by format (development tasks)

Episodes draw tasks with replacement, so the interval ignores task clustering. It is a pilot sanity check, not a result.

| format | n | successes | success rate | Wilson lo | Wilson hi | missed call | out-of-list | schema-invalid | mean tokens | hit cap |
|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | 200 | 193 | 0.965 | 0.93 | 0.983 | 0 | 0 | 0 | 39.2 | 0 |
| Q8_0 | 100 | 93 | 0.93 | 0.863 | 0.966 | 0.01 | 0 | 0 | 38.2 | 0 |
| Q6_K | 100 | 92 | 0.92 | 0.85 | 0.959 | 0 | 0 | 0 | 40.4 | 0 |
| Q4_K_S | 100 | 95 | 0.95 | 0.888 | 0.978 | 0.01 | 0 | 0.01 | 38.4 | 0 |

## Log-weight spread on FP16's logs (exact rescoring)

log w = sum of target log probabilities minus FP16's logged ones. The FP16 row is the placebo (A11): arithmetic noise only.

| target | episodes | mean log w | sd log w | median | min | max | share |log w| > 1 | per-token sd |
|---|---|---|---|---|---|---|---|---|
| FP16 | 200 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Q8_0 | 200 | -0.00219 | 0.0568 | 1.25e-06 | -0.27 | 0.319 | 0 | 0.00906 |
| Q6_K | 200 | -0.00764 | 0.122 | -2.53e-05 | -0.455 | 0.673 | 0 | 0.0196 |
| Q4_K_S | 200 | -0.125 | 0.577 | -0.0022 | -3.62 | 0.423 | 0.05 | 0.094 |

## Decision A3: self drift against real spread

| format | episodes | self-drift sd | real spread sd | ratio | < 0.1? |
|---|---|---|---|---|---|

Not computable yet.

Reading used for the FP16 row: its self drift is compared with the smallest quantized spread. Decisions.md does not say which spread FP16 is compared with; this is the strictest choice and is open to correction.

## G2: self-rescoring tolerance

Each row: a format rescores its own logged tokens. The difference should be zero in exact arithmetic. G2 needs FP16 within the tolerance in the mode the study uses.

| format | mode | episodes | max per-token |diff| | max episode |diff| | within 0.0001 / 0.01? |
|---|---|---|---|---|---|
| FP16 | exact | 200 | 0 | 0 | pass |

## Finding 1 on this hardware: exact vs batched rescoring

| format | episodes | max per-token |exact - batched| | sd of episode difference | exact s/episode | batched s/episode | exact / batched time |
|---|---|---|---|---|---|---|

## Throughput (input to gate G4)

Single-sequence timing (decision A4). Prefill time includes the first sample. Model loading is reported separately (proposal 3.5).

| run | format | episodes | s/episode | prefill s/episode | decode tok/s | prompt or scored tok/s | episodes per hour | load s |
|---|---|---|---|---|---|---|---|---|
| g3lab-gen-fp16 | FP16 | 200 | 30.8 | 11.2 | 2.01 | 32.1 | 117 | 1.15 |
| g3lab-gen-q8_0 | Q8_0 | 100 | 9.47 | 3.33 | 6.22 | 111 | 380 | 18.7 |
| g3lab-gen-q6_k | Q6_K | 100 | 6.01 | 2.86 | 12.8 | 131 | 599 | 13.7 |
| g3lab-gen-q4_k_s | Q4_K_S | 100 | 3.4 | 2.53 | 43.8 | 145 | 1.06e+03 | 10.3 |
| g3lab-exact-fp16-on-fp16 | FP16 | 200 | 30.7 | n/a | n/a | 13 | 117 | 1.11 |
| g3lab-exact-q8_0-on-fp16 | Q8_0 | 200 | 9.54 | n/a | n/a | 41.9 | 377 | 17.7 |
| g3lab-exact-q6_k-on-fp16 | Q6_K | 200 | 5.74 | n/a | n/a | 69.6 | 627 | 13.8 |
| g3lab-exact-q4_k_s-on-fp16 | Q4_K_S | 200 | 3.36 | n/a | n/a | 119 | 1.07e+03 | 11.7 |

## Figure

![spread](spread.png)

