#!/bin/bash
# Resumable job queue for the Can sweeps. Usage: run_can_queue.sh WORKER_ID (0 or 1)
# Each job = (mode, one error setting, all knob values) -> results/can/<mode>_<setting>.csv
cd /home/claude/diffusion_policy && source .venv/bin/activate
OUT=results/can; mkdir -p $OUT
SETS="n t2 t4 b2 b4"
JOBS0=""; JOBS1=""
for s in $SETS; do
  JOBS0="$JOBS0 diffusion:$s:0,0.02,0.05,0.1,0.2,1"
  JOBS1="$JOBS1 adaptive:$s:0.5,1,2"
done
for s in $SETS; do
  JOBS0="$JOBS0 lowpass:$s:0.2,0.5"
  JOBS1="$JOBS1 blend:$s:0.25,0.5,0.75"
done
[ "$1" = "0" ] && JOBS=$JOBS0 || JOBS=$JOBS1
for j in $JOBS; do
  IFS=: read mode s g <<< "$j"
  f=$OUT/${mode}_${s}.csv
  n_expect=$(( $(echo $g | tr ',' '\n' | wc -l) * 50 ))
  if [ -f $f ] && [ $(( $(wc -l < $f) - 1 )) -ge $n_expect ]; then continue; fi
  OMP_NUM_THREADS=1 python dp_robust/shared_autonomy_rm.py --copilot-ckpt ckpt/can/tr0.ckpt --operator-ckpt ckpt/can/tr1.ckpt \
     --mode $mode --settings $s --gamma $g --n-seeds 50 --batch 4 --out $f 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|Killed"
done
echo "worker $1 queue done"
