#!/bin/bash
# Run (or resume) one Block AD run for at most BUDGET seconds. runAD.py checkpoints every 10 time units
# and resumes automatically from runs/AD/AD-<ID>_ckpt.{npz,json}; the physics code is unchanged from the phone.
# usage: run/ad_segment.sh ID [BUDGET_S]     ID = F4 | A4 | 0
set -u
ID=$1; BUDGET=${2:-19200}
case "$ID" in
  F4) V=F; GM=4; T=60 ;;
  A4) V=A; GM=4; T=60 ;;
  0)  V=0; GM=0; T=30 ;;
  *) echo "unknown run id $ID"; exit 2 ;;
esac
cd "$(git rev-parse --show-toplevel)/work/SW11/S11"; mkdir -p runs/AD logs
OUT=runs/AD/AD-$ID.json; LOG=logs/AD-$ID.log
if [ -e "$OUT" ]; then echo "AD-$ID already finished"; echo "state=done" >> "$GITHUB_OUTPUT"; exit 0; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
{ echo "SEGMENT $(date -u +%FT%TZ) platform=github-actions $(uname -m) $(python3 -V 2>&1)" \
       "numpy=$(python3 -c 'import numpy;print(numpy.__version__)') scipy=$(python3 -c 'import scipy;print(scipy.__version__)')" \
       "md5 runAD=$(md5sum code/runAD.py|cut -c1-12) s11lib=$(md5sum code/s11lib.py|cut -c1-12) s11k.c=$(md5sum code/s11k.c|cut -c1-12)" \
       "budget=${BUDGET}s"; } >> "$LOG"
timeout --signal=TERM "$BUDGET" python3 -I code/runAD.py ../../round11_kit/data/A0_tT.npz \
  ../../round11_kit/reference/fs3d_ref.py "$V" "$GM" "$T" "$OUT" >> "$LOG" 2>&1
rc=$?
tail -3 "$LOG"
if [ -e "$OUT" ]; then st=done; elif [ $rc -eq 124 ]; then st=partial; else st=failed; fi
echo "SEGMENT END $(date -u +%FT%TZ) rc=$rc state=$st" >> "$LOG"; echo "state=$st" >> "$GITHUB_OUTPUT"
[ "$st" = failed ] && exit $rc || exit 0
