#!/bin/bash
# Koios/AxBench run matrix on skylla: DESIGNS x CONFIGS in one tag. A config is a named env bundle:
#   full     all techniques incl. msb, -nodsp
#   nomsb    all techniques except msb, -nodsp            (approximation without precision scaling)
#   msbonly  AXFPGA_TECHNIQUES=msb, -nodsp                 (precision scaling only)
#   dsp      all techniques incl. msb, DSP inference on (no --nodsp)
#   dspnomsb all techniques except msb, DSP inference on
#   share    no search: scripts/koios_share.py (total vs cone LUT, nodsp and dsp) for the design
#   twostage exact msb stage (AXFPGA_MSB_STAGE=1), then every technique except msb on the trimmed design, -nodsp
# Concurrency: at most MAXJOBS runs at once (default CORES / INNER = 80 / 8 = 10), each with --inner-jobs INNER,
# so the 80 cores are used without oversubscription. Runs are queued in DESIGNS-major order.
# Every env var a run sees is written out explicitly in the generated script (see --dry-run).
# Usage: [DESIGNS=..] [CONFIGS=..] [SITES=output] [SEED=1] [INNER=8] [CORES=80] [MAXJOBS=..] [BUDGET_FE=..]
#        scripts/skylla/run_matrix.sh [--dry-run] [TAG]
# Remote: ~/AxFPGA-koios/runs/koios_sites_<TAG>/<design>_<config>/{out,build}, log ~/AxFPGA-koios/matrix_<TAG>.log
# Collect: scripts/koios_report.py runs/koios_sites_<TAG>
set -euo pipefail
DRY=0
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
HOST=${AXFPGA_SKYLLA:-cntouma@skylla.physics.auth.gr}
REMOTE_DIR=${AXFPGA_REMOTE_DIR:-AxFPGA-koios}
TAG=${1:-$(date +%Y%m%d_%H%M)}
DESIGNS=${DESIGNS:-koios_conv_layer koios_tpu_small_os}
CONFIGS=${CONFIGS:-full nomsb msbonly dsp}
SITES=${SITES:-output}               # KOIOS_SITES profile
SEED=${SEED:-1}
INNER=${INNER:-8}
CORES=${CORES:-80}
MAXJOBS=${MAXJOBS:-$(( CORES / INNER > 0 ? CORES / INNER : 1 ))}
CONTEXT_MAX_S=${CONTEXT_MAX_S:-60}
ALL_TECH=trunc,msb,loa,lpa,nibble,ppg,ppl,csd,trunc_reg
NOMSB_TECH=${ALL_TECH//msb,/}
# caller overrides passed through to every run (a config's own setting wins for AXFPGA_TECHNIQUES)
PASS=$(for v in KOIOS_SQNR_DB KOIOS_MRED_PCT KOIOS_WCE_PCT KOIOS_STIM AXFPGA_TIE AXFPGA_ALGORITHM AXFPGA_BUDGET_S \
               AXFPGA_MERGE AXFPGA_BIAS_FOLD AXFPGA_SWEEP_LIMIT AXFPGA_FRONT_POINTS; do [ -n "${!v:-}" ] && printf 'export %s=%q\n' "$v" "${!v}"; done; true)
[ -n "${BUDGET_FE:-}" ] && PASS+=$'\n'"export AXFPGA_BUDGET_FE=$BUDGET_FE"

config_env() {   # config -> "ENV=.. ENV=..|suite flags" ; unknown config: exit 1
    case $1 in
        full)     echo "AXFPGA_TECHNIQUES=$ALL_TECH|--nodsp" ;;
        nomsb)    echo "AXFPGA_TECHNIQUES=$NOMSB_TECH|--nodsp" ;;
        msbonly)  echo "AXFPGA_TECHNIQUES=msb|--nodsp" ;;
        dsp)      echo "AXFPGA_TECHNIQUES=$ALL_TECH|" ;;
        dspnomsb) echo "AXFPGA_TECHNIQUES=$NOMSB_TECH|" ;;
        share)    echo "|share" ;;
        twostage) echo "AXFPGA_MSB_STAGE=1 AXFPGA_TECHNIQUES=$NOMSB_TECH|--nodsp" ;;
        *) echo "unknown config '$1' (full nomsb msbonly dsp dspnomsb share twostage)" >&2; return 1 ;;
    esac
}

JOBS=""
N=0
for d in $DESIGNS; do for c in $CONFIGS; do
    ce=$(config_env "$c"); envs=${ce%%|*}; flags=${ce#*|}
    o="\$R/${d}_$c"
    if [ "$flags" = share ]; then
        cmd="\$PY scripts/koios_share.py -b $d --build-dir $o/build -o $o/out"
    else
        cmd="env $envs KOIOS_SITES=$SITES \$PY scripts/run_suite.py -b $d $flags --no-cache --inner-jobs $INNER --build-dir $o/build -o $o/out"
    fi
    JOBS+="run ${d}_$c '$cmd'"$'\n'
    N=$((N + 1))
done; done

cd "$(dirname "$0")/../.."
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
SYNC=(rsync -az -e "$SSH"
    --exclude=.git --exclude=build --exclude=.venv --exclude='__pycache__' --exclude=.pytest_cache --exclude='*.egg-info'
    --exclude='reports*' --exclude=/runs --exclude='slurm-*' --exclude=smoke --exclude=.ua --exclude='*.vvp' --exclude='*.vcd'
    ./ "$HOST:$REMOTE_DIR/")
read -r -d '' REMOTE <<RSCRIPT || true
cd ~/$REMOTE_DIR
export PY=\$HOME/AxFPGA/.venv/bin/python PATH=\$HOME/opt/mm/root/envs/iv/bin:\$PATH PYTHONPATH=\$PWD:\$PWD/scripts
command -v iverilog >/dev/null || { echo "iverilog not on PATH"; exit 1; }
export AXFPGA_STACK=1 AXFPGA_GATE_ALL=1 AXFPGA_CONTEXT_MAX_S=$CONTEXT_MAX_S AXFPGA_TIE=1 AXFPGA_MERGE=1 KOIOS_STIM=int8
export AXFPGA_GOAL=lut_mred AXFPGA_PROVE=0 AXFPGA_ALGORITHM=NSGA2 AXFPGA_FRONT_POINTS=32 AXFPGA_SEED=$SEED \\
  AXFPGA_NO_CACHE=1 AXFPGA_YOSYS_CPU_S=7200 PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PASS
export R=runs/koios_sites_$TAG
mkdir -p \$R
echo "== matrix $TAG: $N runs, max $MAXJOBS at once, inner $INNER"
run() {   # name command
  while [ "\$(jobs -rp | wc -l)" -ge $MAXJOBS ]; do wait -n || true; done
  (
    echo "== \$1 start \$(date '+%F %T')"
    mkdir -p \$R/\$1
    bash -c "\$2" > \$R/\$1.log 2>&1 || echo "== \$1 exit \$?"
    echo "== \$1 done \$(date '+%F %T')"
  ) &
}
$JOBS
wait
echo "== all done \$(date '+%F %T')"
RSCRIPT
LAUNCH="cd ~/$REMOTE_DIR && cat > matrix_$TAG.sh && test -s matrix_$TAG.sh && { nohup bash matrix_$TAG.sh > matrix_$TAG.log 2>&1 < /dev/null & } && echo started matrix_$TAG"
if [ $DRY = 1 ]; then
    echo "# plan: $N runs (designs: $DESIGNS; configs: $CONFIGS), max $MAXJOBS concurrent x inner $INNER = $((MAXJOBS * INNER)) of $CORES cores"
    echo "${SYNC[*]}"; echo "$SSH $HOST '$LAUNCH' <<< script:"; echo "$REMOTE"
    exit 0
fi
"${SYNC[@]}"
$SSH "$HOST" "$LAUNCH" <<< "$REMOTE"
echo "log: $SSH $HOST tail -f $REMOTE_DIR/matrix_$TAG.log"
