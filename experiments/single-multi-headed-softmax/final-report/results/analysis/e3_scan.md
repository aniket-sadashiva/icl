# E3: learning-rate scan at d = 64 (seed 501, 72,000 updates)

A = learned fraction averaged over the first 4,000 updates (the paper's tuning rule); B = level (median learned fraction over the last 2,000 updates). Onsets in updates.

| optimizer | lr | status | A | B (level) | relative onset | onset LF 0.2 | LF 0.3 | LF 0.4 |
|---|---|---|---|---|---|---|---|---|
| Muon | 0.0003 | completed | -0.004 | 0.519 | 31,400 | 28,200 | 34,600 | 45,800 |
| Muon | 0.001 | completed | -0.001 | 0.537 | 11,800 | 10,000 | 12,800 | 18,200 |
| Muon | 0.003 | completed | 0.058 | 0.525 | 4,448 | 3,712 | 4,992 | 7,680 |
| Muon | 0.01 | completed | 0.244 | 0.490 | 1,568 | 1,312 | 2,112 | 3,440 |
| Muon | 0.03 | completed | 0.250 | 0.399 | 816 | 816 | 2,544 | 56,600 |
| Muon | 0.1 | completed | 0.058 | 0.035 | - | - | - | - |
| Muon | 0.2 | completed | -0.015 | -0.009 | - | - | - | - |
| Adam | 1e-05 | completed | -0.002 | 0.520 | 17,600 | 14,600 | 20,000 | 31,800 |
| Adam | 3e-05 | completed | 0.003 | 0.540 | 6,288 | 5,472 | 6,976 | 10,000 |
| Adam | 0.0001 | completed | 0.101 | 0.524 | 3,248 | 2,816 | 3,760 | 5,488 |
| Adam | 0.0003 | completed | 0.100 | 0.476 | 3,264 | 3,008 | 4,208 | 6,976 |
| Adam | 0.001 | completed | -0.001 | -0.004 | - | - | - | - |
| Adam | 0.003 | diverged | - | - | - | - | - | - |
| SGD | 0.001 | completed | -0.001 | 0.277 | 63,200 | 65,600 | - | - |
| SGD | 0.003 | completed | -0.001 | 0.378 | 31,600 | 33,000 | 46,400 | - |
| SGD | 0.01 | completed | -0.002 | 0.178 | 22,600 | 54,200 | - | - |
| SGD | 0.03 | completed | -0.004 | -0.001 | - | - | - | - |
| SGD | 0.1 | diverged | - | - | - | - | - | - |

Selections: {"muon": {"A": 0.03, "B": 0.001}, "adam": {"A": 0.0001, "B": 3e-05}, "sgd": {"A": 0.003, "B": 0.003}}
Extensions needed: none
Scan runs without an outcome yet: none
