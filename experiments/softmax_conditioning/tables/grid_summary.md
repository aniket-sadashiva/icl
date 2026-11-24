## Selected settings (tuning seed) and confirmed results (5 fresh seeds)

| condition | optimizer | fastest setting | onset, median (range) | most accurate setting | held-out MSE/d at 40, mean (range) | equal-weight direction error |
|---|---|---|---|---|---|---|
| κ = 1 | Adam | lr 0.0003, beta1 0.9, beta2 0.999 | 310 (250–460) | lr 0.0001, beta1 0.9, beta2 0.999 | 0.3521 (0.3486–0.3559) | 0.361 |
| κ = 1 | Muon | lr 0.03, momentum 0.9, aux_lr 0.0001 | 130 (110–180) | lr 0.003, momentum 0.9, aux_lr 0.0001 | 0.3536 (0.3505–0.3566) | 0.365 |
| κ = 1 | SGD | lr 0.03, momentum 0.95 | 5700 (5000–6000) | lr 0.003, momentum 0.95 | 0.9200 (0.6676–0.9890) | 0.933 |
| κ = 10 | Adam | lr 0.0003, beta1 0.9, beta2 0.999 | 300 (220–380) | lr 0.0001, beta1 0.95, beta2 0.999 | 0.3418 (0.3390–0.3459) | 0.437 |
| κ = 10 | Muon | lr 0.01, momentum 0.9, aux_lr 0.001 | 180 (160–190) | lr 0.003, momentum 0.9, aux_lr 0.0001 | 0.3444 (0.3385–0.3491) | 0.443 |
| κ = 10 | SGD | lr 0.03, momentum 0.95 | 1280 (1160–1450) | lr 0.01, momentum 0.9 | 0.3706 (0.3571–0.3921) | 0.481 |
| κ = 100 | Adam | lr 0.0003, beta1 0.9, beta2 0.999 | 150 (110–190) | lr 0.0001, beta1 0.95, beta2 0.999 | 0.2810 (0.2783–0.2830) | 0.607 |
| κ = 100 | Muon | lr 0.01, momentum 0.9, aux_lr 0.001 | 110 (110–130) | lr 0.003, momentum 0.9, aux_lr 0.0001 | 0.2788 (0.2742–0.2829) | 0.577 |
| κ = 100 | SGD | lr 0.03, momentum 0.95 | 390 (350–450) | lr 0.03, momentum 0 | 0.2984 (0.2922–0.3104) | 0.659 |

## When each direction is learned (fast settings): median update over 5 seeds at which err_j < 0.5 for two consecutive evaluations

| condition | optimizer | directions 1–10 | directions learned by update 2,000 / 12,000 | update of direction 6 ÷ direction 1 |
|---|---|---|---|---|
| κ = 1 | Adam | 310, 340, 350, 300, 280, 310, 300, 320, 340, 290 | 20 / 20 | 1.0× |
| κ = 1 | Muon | 200, 140, 170, 160, 170, 180, 220, 180, 190, 140 | 20 / 20 | 0.9× |
| κ = 1 | SGD | 6000, 4800, 6200, 5800, 4800, 6200, 6400, 5100, 6400, 5400 | 0 / 20 | 1.0× |
| κ = 10 | Adam | 80, 100, 130, 140, 170, 200, 260, 320, 390, 410 | 13 / 13 | 2.5× |
| κ = 10 | Muon | 110, 120, 130, 140, 150, 170, 180, 230, 210, 220 | 12 / 12 | 1.5× |
| κ = 10 | SGD | 700, 670, 750, 760, 830, 900, 880, 1110, 1290, 1650 | 10 / 10 | 1.3× |
| κ = 100 | Adam | 50, 70, 100, 120, 210, 270, 470, 670, 1030, 4700 | 9 / 10 | 5.4× |
| κ = 100 | Muon | 80, 90, 100, 120, 140, 170, 190, 340, 770, — | 9 / 9 | 2.1× |
| κ = 100 | SGD | 270, 280, 320, 340, 430, 590, 700, 1440, —, — | 8 / 8 | 2.2× |

## When each direction is learned (accurate settings): median update over 5 seeds at which err_j < 0.5 for two consecutive evaluations

| condition | optimizer | directions 1–10 | directions learned by update 2,000 / 12,000 | update of direction 6 ÷ direction 1 |
|---|---|---|---|---|
| κ = 1 | Adam | 560, 510, 610, 560, 480, 550, 570, 520, 580, 500 | 20 / 20 | 1.0× |
| κ = 1 | Muon | 770, 720, 750, 770, 740, 820, 800, 760, 820, 710 | 20 / 20 | 1.1× |
| κ = 1 | SGD | —, —, —, —, —, —, —, —, —, — | 0 / 0 | n/a |
| κ = 10 | Adam | 200, 240, 270, 290, 340, 440, 510, 680, 850, 960 | 12 / 13 | 2.2× |
| κ = 10 | Muon | 390, 440, 460, 480, 530, 590, 640, 690, 760, 810 | 12 / 13 | 1.5× |
| κ = 10 | SGD | 2800, 2700, 2900, 2900, 3000, 3100, 3300, 3700, 3700, 3700 | 0 / 13 | 1.1× |
| κ = 100 | Adam | 120, 170, 220, 290, 400, 640, 880, 1490, 2500, 5400 | 8 / 10 | 5.3× |
| κ = 100 | Muon | 300, 360, 400, 450, 500, 610, 740, 940, 1690, 5000 | 9 / 10 | 2.0× |
| κ = 100 | SGD | 3300, 3500, 3800, 3900, 4200, 4700, 5400, 6400, 8500, — | 0 / 9 | 1.4× |

## Device per condition

| condition | device | runs |
|---|---|---|
| κ = 1 | cpu | 102 |
| κ = 10 | NVIDIA A100 80GB PCIe | 102 |
| κ = 100 | NVIDIA A100 80GB PCIe | 102 |
