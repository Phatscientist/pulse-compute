#!/bin/bash
# Run (or resume) one V11 job for at most BUDGET seconds. run_A.py and run_D.py checkpoint into work/V11/ck/ and
# resume from it. usage: run/v11_job.sh JOB [BUDGET_S]    JOB = A0 | AF4 | AA4 | DE8 | B
set -u
JOB=$1; BUDGET=${2:-19200}
cd "$(git rev-parse --show-toplevel)"; V=work/V11; C=code/V11; A0=data/A0_tT.npz; H1=ref/h1_reference_model.py
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
case "$JOB" in
  A0)  OUT=$V/runs/A/S6-0_g0_h0.08.json; CMD="python3 -I $C/run_A.py $A0 0 0 1 8 $OUT $V/ck/A0" ;;
  AF4) OUT=$V/runs/A/S6-F_g4_h0.08.json; CMD="python3 -I $C/run_A.py $A0 F 4 1 8 $OUT $V/ck/AF4" ;;
  AA4) OUT=$V/runs/A/S6-A_g4_h0.08.json; CMD="python3 -I $C/run_A.py $A0 A 4 4 4 $OUT $V/ck/AA4" ;;
  DE8) OUT=$V/runs/D/E8.json;            CMD="python3 -I $C/run_D.py E8 $OUT $V/ck/DE8" ;;
  B)   OUT=$V/runs/B/DONE;               CMD="" ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
LOG=$V/logs/$JOB.log
if [ -e "$OUT" ]; then echo "$JOB already finished"; echo "state=done" >> "$GITHUB_OUTPUT"; exit 0; fi
{ echo "SEGMENT $(date -u +%FT%TZ) platform=github-actions $(uname -m) $(python3 -V 2>&1)" \
       "numpy=$(python3 -c 'import numpy;print(numpy.__version__)') scipy=$(python3 -c 'import scipy;print(scipy.__version__)')" \
       "md5 $(cd $C && md5sum *.py *.c | awk '{printf "%s=%s ", $2, substr($1,1,12)}')budget=${BUDGET}s"; } >> "$LOG"
T0=$(date +%s)
if [ "$JOB" = B ]; then
  rc=0
  for s in 1 8; do for sb in 12 24; do for p in coherent additive; do for m in 0.15 0.3; do
    f=$V/runs/B/${p}_m${m}_s${s}_sig$((sb * s)).json
    [ -e "$f" ] && continue
    left=$(( BUDGET - ($(date +%s) - T0) )); [ $left -le 60 ] && { rc=124; break 4; }
    echo "RUN $f $(date -u +%FT%TZ)" >> "$LOG"
    timeout --signal=TERM $left python3 -I $C/laneB_v11.py $H1 $s $p $m $sb $f >> "$LOG" 2>&1 || { rc=$?; [ $rc -eq 124 ] && break 4; }
  done; done; done; done
  if [ $rc -ne 124 ]; then python3 -I $C/laneB_v11.py --gb1 $V/runs/B $V/runs/B >> "$LOG" 2>&1; touch "$OUT"; fi
else
  timeout --signal=TERM "$BUDGET" $CMD >> "$LOG" 2>&1; rc=$?
fi
tail -3 "$LOG"
if [ -e "$OUT" ]; then st=done; elif [ $rc -eq 124 ]; then st=partial; else st=failed; fi
echo "SEGMENT END $(date -u +%FT%TZ) rc=$rc state=$st" >> "$LOG"; echo "state=$st" >> "$GITHUB_OUTPUT"
[ "$st" = failed ] && exit $rc || exit 0
