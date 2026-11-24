## 1. Onset at every update where Adam and Muon are one evaluation apart

Each run replayed at every update (Adam and Muon over updates 0-300, SGD over 0-2,000); every replay reproduces the run's logged evaluations exactly. Onset: the first of two consecutive evaluations with learned fraction >= 0.5.

| d | N | optimizer | every 10 updates (seeds 10, 11, 12) | every update (seeds 10, 11, 12) | median, every update |
|---|---|---|---|---|---|
| 4 | 31 | Adam | 80, 90, 80 | 76, 84, 79 | 79 |
| 4 | 31 | Muon | 70, 70, 70 | 65, 68, 65 | 65 |
| 4 | 31 | SGD | 1070, 710, 1180 | 1064, 703, 1162 | 1064 |
| 8 | 127 | Adam | 90, 80, 120 | 86, 79, 114 | 86 |
| 8 | 127 | Muon | 70, 80, 80 | 68, 73, 76 | 73 |
| 8 | 127 | SGD | 1580, 1230, 1670 | 1578, 1229, 1665 | 1578 |

At (4, 31): Muon lead every 10 updates 1.14×, every update 1.22×. At every update SGD reaches onset 13.5× later than Adam and 16.4× later than Muon.
At (8, 127): Muon lead every 10 updates 1.12×, every update 1.18×. At every update SGD reaches onset 18.3× later than Adam and 21.6× later than Muon.

## 2. Onset relative to each run's own level

Level: median learned fraction over the last 1,000 updates. Relative onset: the first of two consecutive evaluations (every 10 updates) at or above half the level. Runs with a level below 0.05 did not learn and have no relative onset. Medians over 3 seeds; a median counts only if 2 of 3 seeds have a value.

| d | N | N/d | level Adam | level Muon | level SGD | relative onset Adam | relative onset Muon | relative onset SGD | Muon lead |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 3 | 0.38 | 0.50 | 0.50 | -0.00 | 220 (210–240) | 90 (90–100) | did not learn | 2.4× |
| 8 | 7 | 0.88 | 0.45 | 0.44 | 0.00 | 170 (140–210) | 80 (80–90) | did not learn (1/3 seeds did) | 2.1× |
| 8 | 11 | 1.4 | 0.52 | 0.51 | 0.48 | 160 (120–170) | 80 (70–80) | 2,540 (1,920–4,370) | 2.0× |
| 8 | 17 | 2.1 | 0.63 | 0.62 | 0.60 | 140 (130–150) | 80 (80–90) | 2,460 (1,560–3,730) | 1.8× |
| 8 | 31 | 3.9 | 0.76 | 0.76 | 0.73 | 120 (110–120) | 80 (70–80) | 1,740 (1,430–2,210) | 1.5× |
| 8 | 47 | 5.9 | 0.82 | 0.82 | 0.80 | 130 (110–140) | 80 (70–80) | 1,490 (1,460–2,260) | 1.6× |
| 8 | 63 | 7.9 | 0.86 | 0.86 | 0.85 | 110 (110–110) | 70 (70–70) | 1,490 (1,290–1,520) | 1.6× |
| 8 | 127 | 16 | 0.93 | 0.92 | 0.92 | 90 (80–120) | 80 (70–80) | 1,580 (1,230–1,670) | 1.1× |
| 4 | 31 | 7.8 | 0.85 | 0.85 | 0.84 | 80 (80–80) | 70 (70–70) | 1,070 (700–1,160) | 1.1× |
| 16 | 31 | 1.9 | 0.62 | 0.60 | 0.54 | 210 (160–220) | 80 (80–90) | 2,660 (2,350–3,150) | 2.6× |
| 32 | 31 | 0.97 | 0.45 | 0.41 | 0.27 | 410 (390–500) | 110 (110–110) | 4,410 (3,640–6,300) | 3.7× |
| 64 | 31 | 0.48 | 0.54 | 0.09 | 0.04 | 1,720 (1,560–1,740) | 130 (110–140) | did not learn (1/3 seeds did) | 13.2× |
| 128 | 31 | 0.24 | 0.23 | -0.00 | -0.01 | 5,920 (5,300–5,980) | did not learn | did not learn | — |
