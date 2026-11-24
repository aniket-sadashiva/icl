| condition | optimizer | median update at which direction j is learned (err_j < 0.5): j = 1, 5, 10, 15, 20 | directions learned by the end (median) |
|---|---|---|---|
| 1 | Muon | 800, 800, 700, 700, 800 | 20 |
| 1 | Adam | 600, 500, 500, 600, 600 | 20 |
| 1 | SGD + momentum | 8300, 8200, 8200, 8100, 8300 | 20 |
| 10 | Muon | 400, 500, 800, not by 12k, not by 12k | 13 |
| 10 | Adam | 200, 300, 900, not by 12k, not by 12k | 14 |
| 10 | SGD + momentum | 2800, 3000, 3700, not by 12k, not by 12k | 13 |
| 100 | Muon | 200, 500, not by 12k, not by 12k, not by 12k | 9 |
| 100 | Adam | 100, 400, 5900, not by 12k, not by 12k | 10 |
| 100 | SGD + momentum | 3400, 4300, not by 12k, not by 12k, not by 12k | 8 |
| 100 rotated | Muon | 200, 400, not by 12k, not by 12k, not by 12k | 9 |
| 100 rotated | Adam | 100, 300, not by 12k, not by 12k, not by 12k | 9 |
| 100 rotated | SGD + momentum | 900, 1300, not by 12k, not by 12k, not by 12k | 9 |
