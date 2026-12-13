# E5: cost per update and cost to onset

Per-update time: median of 3 repeats (training step only). Operations: matrix-product FLOPs per update (forward+backward + optimizer step).

| measurement | d | optimizer | ms/update | GFLOP/update | relative to Adam (time, FLOP) |
|---|---|---|---|---|---|
| cpu-armada1 | 20 | Adam | 11.82 | 2.18 | 1.00, 1.00 |
| cpu-armada1 | 20 | Muon | 48.69 | 4.19 | 4.12, 1.92 |
| cpu-armada1 | 20 | SGD | 11.57 | 2.18 | 0.98, 1.00 |
| cpu-armada1 | 64 | Adam | 12.75 | 2.30 | 1.00, 1.00 |
| cpu-armada1 | 64 | Muon | 49.52 | 4.31 | 3.88, 1.88 |
| cpu-armada1 | 64 | SGD | 12.21 | 2.30 | 0.96, 1.00 |
| gpu-armada | 20 | Adam | 2.54 | 2.18 | 1.00, 1.00 |
| gpu-armada | 20 | Muon | 6.00 | 4.19 | 2.36, 1.92 |
| gpu-armada | 20 | SGD | 2.02 | 2.18 | 0.80, 1.00 |
| gpu-armada | 64 | Adam | 2.19 | 2.30 | 1.00, 1.00 |
| gpu-armada | 64 | Muon | 5.93 | 4.31 | 2.70, 1.88 |
| gpu-armada | 64 | SGD | 2.28 | 2.30 | 1.04, 1.00 |

## Cost to onset, kappa sweep (d = 20, batch 64; onset = LF >= 0.5, median of seeds 601-603)

| kappa | optimizer | onset (updates) | time to onset, cpu-armada1 (s) | time to onset, gpu-armada (s) | GFLOP to onset | Adam / this (updates, cpu-armada1, gpu-armada, FLOP) |
|---|---|---|---|---|---|---|
| 1 | Muon | 256 | 12.5 | 1.5 | 1,073 | 1.69, 0.41, 0.71, 0.88 |
| 1 | Adam | 432 | 5.1 | 1.1 | 941 | 1.00, 1.00, 1.00, 1.00 |
| 1 | SGD | 8,200 | 94.9 | 16.6 | 17,864 | 0.05, 0.05, 0.07, 0.05 |
| 10 | Muon | 208 | 10.1 | 1.2 | 872 | 1.69, 0.41, 0.72, 0.88 |
| 10 | Adam | 352 | 4.2 | 0.9 | 767 | 1.00, 1.00, 1.00, 1.00 |
| 10 | SGD | 2,224 | 25.7 | 4.5 | 4,845 | 0.16, 0.16, 0.20, 0.16 |
| 100 | Muon | 112 | 5.5 | 0.7 | 469 | 1.43, 0.35, 0.61, 0.74 |
| 100 | Adam | 160 | 1.9 | 0.4 | 349 | 1.00, 1.00, 1.00, 1.00 |
| 100 | SGD | 640 | 7.4 | 1.3 | 1,394 | 0.25, 0.26, 0.31, 0.25 |

## Cost to onset, d sweep (N = 40, relative onset, three-seed medians, original settings)

| d | optimizer | onset (updates) | time, cpu-armada1 (s) | time, gpu-armada (s) | GFLOP | Adam / this (updates, time per measurement, FLOP) |
|---|---|---|---|---|---|---|
| 20 | Muon | 176 | 8.6 | 1.1 | 738 | 1.73, 0.42, 0.73, 0.90 |
| 20 | Adam | 304 | 3.6 | 0.8 | 662 | 1.00, 1.00, 1.00, 1.00 |
| 20 | SGD | 6,480 | 75.0 | 13.1 | 14,117 | 0.05, 0.05, 0.06, 0.05 |
| 64 | Muon | 864 | 42.8 | 5.1 | 3,724 | 3.37, 0.87, 1.25, 1.80 |
| 64 | Adam | 2,912 | 37.1 | 6.4 | 6,688 | 1.00, 1.00, 1.00, 1.00 |
| 64 | SGD | 21,000 | 256.4 | 47.8 | 48,232 | 0.14, 0.14, 0.13, 0.14 |
