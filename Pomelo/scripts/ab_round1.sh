#!/bin/bash
# Round 1 confirmation: interleaved A/B, base vs expandable_segments (compile, 48 x 1)
cd "$(dirname "$0")/../.." || exit 1
PY=/opt/conda/envs/PhysDock-cu124/bin/python
ARGS="compile=true data.batch_size=48 data.num_workers=32 --save"
for i in 1 2 3; do
  echo -n "base      "
  $PY Pomelo/scripts/bench_step.py $ARGS 2>/dev/null | tail -1
  echo -n "expand    "
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY Pomelo/scripts/bench_step.py $ARGS 2>/dev/null | tail -1
done
