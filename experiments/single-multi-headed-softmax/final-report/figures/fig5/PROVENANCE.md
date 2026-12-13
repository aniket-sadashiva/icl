# Figure 5 with the grey region relabelled (2026-12-11)
- Script: scripts/fig5_relabel.py = tmp/poster-20261206/floor/floor_relative_onset.py (sha256 b2c0900defe1460c2847a0d828c48af74948d2ed51921dd5dbe55b488e659e03) with the label string changed.
- Data: /scratch/aniketsadashiva/tmp/poster-20261206/floor/poster_b64_directions.json (sha256 bf720125b8671a0417373bc0e245143dffb8cfba666cd2290f7258ec61e9ad0e).
- Command: cd figures/fig5 && . /scratch/aniketsadashiva/tmp/poster-20261206/env.sh && python -I ../../scripts/fig5_relabel.py /scratch/aniketsadashiva/tmp/poster-20261206/floor/poster_b64_directions.json .
- Check: floor_relative_onset.json and .md are byte-identical to the Dec 7 outputs, so every number is unchanged.
