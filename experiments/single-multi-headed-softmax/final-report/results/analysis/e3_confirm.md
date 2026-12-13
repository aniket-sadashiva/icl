# E3 confirmation: learning rates at d = 64 (N = 40, batch 64, 72,000 updates), seeds 10-12, all on CPU

Selections on the tuning seed (results/analysis/e3_scan.md): {"muon": {"A": 0.03, "B": 0.001}, "adam": {"A": 0.0001, "B": 3e-05}, "sgd": {"A": 0.003, "B": 0.003}}.
Onsets in updates, median [range]; level = median LF over the last 2,000 updates.

| optimizer | lr | role | level | relative onset | LF 0.2 | LF 0.3 | LF 0.4 |
|---|---|---|---|---|---|---|---|
| Muon | 0.03 | original, A | 0.435 [0.429-0.448] (3 seeds) | 768 [704-864] | 720 [592-816] | 1,472 [1,264-1,712] | 4,544 [4,112-5,680] |
| Muon | 0.01 | extra | 0.523 [0.518-0.531] (3 seeds) | 1,664 [1,584-1,680] | 1,296 [1,232-1,360] | 1,936 [1,888-2,096] | 3,104 [3,024-3,840] |
| Muon | 0.001 | B | 0.572 [0.569-0.575] (3 seeds) | 12,200 [11,600-12,800] | 10,400 [10,000-10,400] | 12,800 [11,800-13,400] | 16,800 [16,000-19,000] |
| Adam | 0.0003 | original | 0.499 [0.496-0.506] (3 seeds) | 3,424 [2,912-3,808] | 2,832 [2,576-3,104] | 4,144 [3,472-4,368] | 6,128 [5,616-6,976] |
| Adam | 0.0001 | A | 0.554 [0.551-0.559] (3 seeds) | 3,472 [3,456-3,728] | 2,960 [2,832-2,976] | 3,856 [3,744-4,016] | 5,328 [5,200-5,712] |
| Adam | 3e-05 | B | 0.574 [0.572-0.579] (3 seeds) | 6,848 [6,704-6,880] | 5,648 [5,328-5,696] | 7,056 [7,056-7,152] | 10,000 [9,400-10,600] |
| SGD | 0.01 | original | 0.189 [0.185-0.207] (3 seeds) | 21,000 [18,800-26,400] | 34,600 [33,200-37,200] | not reached | not reached |
| SGD | 0.003 | A, B | 0.392 [0.390-0.414] (3 seeds) | 30,800 [30,200-37,200] | 34,000 [30,400-37,200] | 42,800 [35,600-43,000] | 61,000 [53,000-64,200] |

## Adam vs Muon at d = 64 (Adam onset / Muon onset (Adam/Muon); seeds where Muon is first)

| comparison | rates | relative onset | LF 0.2 | LF 0.3 | LF 0.4 | level Adam / Muon |
|---|---|---|---|---|---|---|
| original settings (tuned at d = 20) | Adam 0.0003 / Muon 0.03 | 3,424 / 768 (4.46x; Muon first 3/3) | 2,832 / 720 (3.93x; Muon first 3/3) | 4,144 / 1,472 (2.82x; Muon first 3/3) | 6,128 / 4,544 (1.35x; Muon first 3/3) | 0.499 / 0.435 |
| criterion A (early learning) | Adam 0.0001 / Muon 0.03 | 3,472 / 768 (4.52x; Muon first 3/3) | 2,960 / 720 (4.11x; Muon first 3/3) | 3,856 / 1,472 (2.62x; Muon first 3/3) | 5,328 / 4,544 (1.17x; Muon first 2/3) | 0.554 / 0.435 |
| criterion B (final level) | Adam 3e-05 / Muon 0.001 | 6,848 / 12,200 (0.56x; Muon first 0/3) | 5,648 / 10,400 (0.54x; Muon first 0/3) | 7,056 / 12,800 (0.55x; Muon first 0/3) | 10,000 / 16,800 (0.60x; Muon first 0/3) | 0.574 / 0.572 |
| Adam A vs Muon 0.01 (deviation) | Adam 0.0001 / Muon 0.01 | 3,472 / 1,664 (2.09x; Muon first 3/3) | 2,960 / 1,296 (2.28x; Muon first 3/3) | 3,856 / 1,936 (1.99x; Muon first 3/3) | 5,328 / 3,104 (1.72x; Muon first 3/3) | 0.554 / 0.523 |

## Best rate per target (lowest three-seed median onset among the rates run on CPU)

| target | Adam: rate, onset | Muon: rate, onset | Adam / Muon |
|---|---|---|---|
| relative | 0.0003, 3,424 | 0.03, 768 | 4.46 |
| 0.2 | 0.0003, 2,832 | 0.03, 720 | 3.93 |
| 0.3 | 0.0001, 3,856 | 0.03, 1,472 | 2.62 |
| 0.4 | 0.0001, 5,328 | 0.01, 3,104 | 1.72 |

## Same job on GPU and CPU (cross-device check; prompts differ, initial weights equal)

| run | GPU level / relative onset | CPU level / relative onset |
|---|---|---|
| d64-N40-adam-lr0.0001-b1_0.6-b2_0.9999-B64-s10-steps72000 | 0.537 / 3,136 | 0.554 / 3,728 |
| d64-N40-adam-lr0.0001-b1_0.6-b2_0.9999-B64-s11-steps72000 | 0.564 / 3,600 | 0.551 / 3,456 |
| d64-N40-adam-lr0.0001-b1_0.6-b2_0.9999-B64-s12-steps72000 | 0.553 / 4,320 | 0.559 / 3,472 |
| d64-N40-adam-lr3e-05-b1_0.6-b2_0.9999-B64-s10-steps72000 | 0.557 / 6,736 | 0.572 / 6,704 |
| d64-N40-adam-lr3e-05-b1_0.6-b2_0.9999-B64-s11-steps72000 | 0.588 / 7,248 | 0.574 / 6,880 |
