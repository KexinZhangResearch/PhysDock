#!/usr/bin/env bash
# The ablation of the ratio of the kinds (0e : 0o : 1o : 1e) of Pomelo: every run the same ratio in the streams and the attention (the streams = heads x head,
# PhysDock.pomelo.configs.ratio_preset), ~the same number of parameters, torch attention (efficient SDPA under float16), the v3 data (5000 systems, no template,
# tmin1, fix), RUN_STEPS steps; the runs of logs/train/.ratio_runs.json, NPAR at a time on this GPU.
#   sh scripts/train/ratio_sweep.sh ratio_4-2-2-2 ratio_8-2-2-1 ...        (names of .ratio_runs.json; default: all)
#   PY=/opt/conda/envs/PhysDock/bin/python NPAR=2 sh scripts/train/ratio_sweep.sh ...
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-/opt/conda/envs/PhysDock-cu124/bin/python}
NPAR=${NPAR:-3}
RUN_STEPS=${RUN_STEPS:-2500}
export PHYSDOCK_ROOT=$ROOT
. "$ROOT/logs/train/.st_common.sh"
COMMON=$(echo "$COMMON" | sed "s/trainer.max_steps=[0-9]*/trainer.max_steps=$RUN_STEPS/; s/trainer.val_check_interval=[0-9]*/trainer.val_check_interval=$RUN_STEPS/")
RUNS=${*:-$($PY -c "import json; print(' '.join(json.load(open('$ROOT/logs/train/.ratio_runs.json'))))")}
for name in $RUNS; do
  head=$($PY -c "import json; h = json.load(open('$ROOT/logs/train/.ratio_runs.json'))['$name']['head']; print('{' + ','.join(f'{k}:{v}' for k, v in h.items()) + '}')")
  seed=$($PY -c "import json; print(json.load(open('$ROOT/logs/train/.ratio_runs.json'))['$name'].get('seed', 0))")
  d="$ROOT/logs/train/$name"
  if ps -eo args | grep 'scripts/train/[t]rain.py' | grep -q "logger.name=$name "; then echo "$name is running, skipped"; continue; fi
  rm -rf "$d"; mkdir -p "$d"
  # running runs: one per run name (every run has dataloader / compile workers with the same command line)
  while [ "$(ps -eo args | grep 'scripts/train/[t]rain.py' | grep -o 'logger.name=ratio_[0-9-]*' | sort -u | wc -l)" -ge "$NPAR" ]; do sleep 20; done
  echo "$(date +%H:%M:%S) start $name head $head"
  nohup $PY "$ROOT/scripts/train/train.py" $COMMON seed=$seed model=pomelo_mini "~model.pomelo" "+model.pomelo.head=$head" model.backend=torch \
    logger.name=$name hydra.run.dir="$d" > "$d/train.log" 2>&1 < /dev/null &
  sleep 30
done
wait
