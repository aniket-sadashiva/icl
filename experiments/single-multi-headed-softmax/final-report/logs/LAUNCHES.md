# Launches (exact commands; times PST)

- 2026-12-11 15:14 armada-fpga: smoke test, `scripts/launch_gpu.sh e3scan 2 --smoke 200 --limit 2 --stagger 5`
  (log logs/smoke-gpu.log; outcomes results/gpu-smoke/): both completed, source 3aa1365b..., A100 80GB PCIe.
- 2026-12-11 15:17 armada-fpga: `setsid nohup scripts/launch_gpu.sh e3scan+e1 20 --stagger 15 > logs/gpu-e3scan-e1.log`
  (E3 scan, 15 runs at seed 501, then E1, 60 runs at seeds 11-12). GPU free of other users' processes at launch
  (only our MPS server); armada's own A100 was busy with another user's jobs, so this campaign uses armada-fpga's.
  Node load at launch 145 on 112 CPUs (another user's CPU jobs), so 20 runs at a time.
- 2026-12-11 15:19: the 15:17 launch exited at once: launch_gpu.sh looked for the MPS daemon with `pgrep -x`, which
  never matches (process names are cut to 15 characters), tried to start a second daemon and stopped under set -e.
  Fixed to `pgrep -f "nvidia-cuda-mps-control -d"` and relaunched with the same command.
- 2026-12-11 15:21 armada1: identity check `scripts/launch_cpu_hybrid.sh identity-check` (log logs/identity-check-armada1.log):
  the wrapper given the Adam arm's own settings on read-in/read-out reproduced k10-adam-...-B64-s601 bit for bit
  over 64 updates (LF at updates 0-64 identical).
- 2026-12-11 15:22 armada1: `setsid nohup scripts/launch_cpu_hybrid.sh run 9 > logs/cpu-hybrid.log` (E4, 9 runs, local
  root /var/tmp/aniketsadashiva-icl-final/cpu-hybrid, copied to results/cpu-hybrid when done).
- 2026-12-11 15:36: copied armada1:/var/tmp/aniketsadashiva-icl-final/cpu-hybrid/ to results/cpu-hybrid/ (rsync -a, run on armada).
- 2026-12-11 15:40 armada1 (idle, load < 1): `scripts/launch_timing.sh cpu results/timing/cpu-armada1.json` (E5 CPU timing).
- 2026-12-11 15:46 armada-fpga: `scripts/launch_gpu.sh e3extra 1 --extra adam:1e-05` (E3 extension: Adam criterion-B best 3e-5 was at the bottom of its window).
- 2026-12-11 15:50 armada-fpga: `scripts/launch_gpu.sh e3extra 1 --extra muon:0.001` (E3 extension, started before the window finished:
  at ~45k-54k updates Muon lr 0.003 had the highest learned fraction and sits at the bottom of the window; selection
  still uses the rule on finished runs, so an unneeded extra point cannot bias it).
- 2026-12-11 15:58 armada-fpga: `scripts/launch_gpu.sh e3confirmlist 5 --extra adam:0.0001,adam:3e-05,sgd:0.003 --stagger 10`
  (E3 confirmations on seeds 10-12 of the final selections: Adam A = 1e-4, Adam B = 3e-5, SGD A = B = 0.003; Muon A =
  0.03 is the original setting, already covered by E1 and seed 10; Muon B waits for the 0.001 extension).
- 2026-12-11 16:08 armada-fpga: `scripts/launch_gpu.sh e3extra 1 --extra muon:0.0003` (E3 extension to the end of Muon's ladder,
  started early: at 63k updates lr 0.001 had LF 0.534, above lr 0.003's final level 0.525).
- 2026-12-11 16:09 armada-fpga: `scripts/launch_gpu.sh e3confirmlist 3 --extra muon:0.001 --stagger 10` (E3 confirmation of Muon B,
  started before its selection was final: lr 0.001 is the likely level-best; if lr 0.0003 wins, its seeds are added).
- 2026-12-11 16:15 armada-fpga: `scripts/launch_gpu.sh e3confirmlist 3 --extra muon:0.01 --stagger 10` (deviation, see DEVIATIONS.md).
- 2026-12-11 16:30 armada-fpga: another user's GPU jobs (gpumd, from ~15:51) took the card; our workers stopped starting runs
  (exclusivity check) and sat idle; armada's A100 was also taken (another user, since the day before). Stopped all
  our idle GPU workers (no run was in progress; no partial outcomes) and quit our MPS daemon. Remaining runs go to CPU.
- 2026-12-11 16:35 CPU (logs/DEVIATIONS.md 16:30), local roots /var/tmp/aniketsadashiva-icl-final/cpu-sweeps:
  armada1: `scripts/launch_cpu_runs.sh e1rest 18` and `scripts/launch_cpu_runs.sh d64 12 --part 0/2`;
  armada3: `scripts/launch_cpu_runs.sh d64 12 --part 1/2` and `scripts/launch_cpu_runs.sh ext 1`.
  (armada2 skipped: a torch import from /scratch did not finish in 7 minutes; armada3's took 4.4 minutes.)
  Smoke test first on armada1 (`ext 1 --smoke 50`, completed, source 3aa1365b..., files removed).
- 2026-12-11 16:50 armada: `setsid nohup scripts/gpu_timing_when_free.sh` (E5 GPU timing only once a card has no other user's process).
- 2026-12-11 18:01: all 43 CPU runs completed (no divergence or failure); copied armada1 and armada3
  /var/tmp/aniketsadashiva-icl-final/cpu-sweeps/ into results/cpu-sweeps/ (rsync -a, run on armada).
- 2026-12-11 18:15: removed the local run copies /var/tmp/aniketsadashiva-icl-final on armada1 and armada3 after an rsync
  dry run showed no file left to copy; removed our MPS folder /tmp/aniketsadashiva-mps on armada-fpga.
- 2026-12-12 13:53 armada (A100 idle: only our own idle MPS server from 12-06 on the card, no other user's process): `scripts/launch_timing.sh cuda results/timing/gpu-armada.json` (E5 GPU timing; the 12-11 watcher had found no free card).
- 2026-12-12 13:54 armada1: `python -I scripts/snr_check.py > results/analysis/snr_check.txt` (Monte Carlo check of the appendix's Adam SNR scaling; numpy only).
  (13:56) finished; the relative output path resolved inside the study tree (launch_timing.sh cd's there), so the JSON was moved to results/timing/gpu-armada.json and the empty folder it created there was removed. Host load average was about 17 on 112 cores; no other process on the GPU besides our idle MPS server.
