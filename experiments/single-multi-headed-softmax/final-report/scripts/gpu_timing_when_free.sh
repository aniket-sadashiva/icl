#!/bin/bash
# E5 GPU timing, run only when a card is free: poll both A100s every 2 minutes; when one has no compute process of
# another user, run scripts/launch_timing.sh there (alone on the card), then exit. Gives up after 90 minutes.
C=/scratch/aniketsadashiva/icl-optimizer-study/final-revision-20261211
myuid=$(id -u)
others() {   # number of compute processes on the host's GPU that belong to another user (uid compare: names get cut)
    ssh -o BatchMode=yes "$1" "for pid in \$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do u=\$(ps -o uid= -p \$pid 2>/dev/null | tr -d ' '); [ -n \"\$u\" ] && [ \"\$u\" != \"$myuid\" ] && echo x; done | wc -l"
}
end=$(( $(date +%s) + 5400 ))
while [ "$(date +%s)" -lt "$end" ]; do
    for h in armada-fpga armada; do
        n=$(others "$h" 2>/dev/null)
        if [ "$n" = "0" ]; then
            echo "$(date '+%F %T') $h: no other user's process on the GPU; timing"
            ssh -o BatchMode=yes "$h" "$C/scripts/launch_timing.sh cuda $C/results/timing/gpu-$h.json" > "$C/logs/timing-gpu-$h.log" 2>&1
            echo "$(date '+%F %T') timing exit $?; others on $h after: $(others "$h")"
            exit 0
        fi
    done
    sleep 120
done
echo "$(date '+%F %T') no GPU became free within 90 minutes"
