#!/usr/bin/env bash
# Run pilot and both bounded waves inside one reserved GPU allocation.
set -euo pipefail
: "${ARCHLAB_OUTPUT:?set the unique NAS run directory}"
: "${ARCHLAB_CHECKPOINT_DIR:?set the run-specific OSS checkpoint directory}"
: "${ARCHLAB_DATA:?set the published visual-action dataset}"
: "${ARCHLAB_PARENT:?set the released Inkling-2-Mini directory}"
: "${ARCHLAB_STORAGE_LAYOUT:?set the absolute site storage-layout.json path}"
root=$(cd "$(dirname "$0")/.." && pwd)
python=${ARCHLAB_PYTHON:-python}
recipe="$root/recipes/rl/inkling_navigation.yaml"
steps=$("$python" -c 'import sys, yaml; c=yaml.safe_load(open(sys.argv[1])); print(c["pilot_steps"],c["wave_one_steps"],c["max_steps"])' "$recipe")
read -r pilot first last <<< "$steps"
mkdir -p "$ARCHLAB_OUTPUT"
exec 9>"$ARCHLAB_OUTPUT/campaign.lock"
flock -n 9 || { echo 'This campaign is already running.' >&2; exit 1; }
resume=${1:-}
if [[ $# -gt 1 || ( -n "$resume" && "$resume" != "--resume" ) ]]; then
    echo 'Usage: run_inkling_visual_actions.sh [--resume]' >&2
    exit 2
fi
if [[ -e "$ARCHLAB_OUTPUT/identity.json" || -e "$ARCHLAB_OUTPUT/first-wave.exit" ]]; then
    if [[ "$resume" != '--resume' ]]; then
        echo 'This campaign already started. Use --resume to recover its verified checkpoint.' >&2
        exit 1
    fi
fi
trainer=("$python" -m torch.distributed.run --standalone --nproc-per-node="${ARCHLAB_GPUS:-8}"
         -m archlab.training.inkling_rl)
args=(--recipe "$recipe" --output "$ARCHLAB_OUTPUT" --checkpoint-dir "$ARCHLAB_CHECKPOINT_DIR"
      --storage-layout "$ARCHLAB_STORAGE_LAYOUT" --data "$ARCHLAB_DATA" --parent "$ARCHLAB_PARENT")
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
# A receipt is written only after the trainer has evaluated a saved checkpoint.
# Verify its identity and completion marker even when re-entering a finished stage.
stage() {
    local step="$1" kind="$2" receipt="wave-$1.json"
    shift 2
    if [[ "$kind" == pilot ]]; then receipt=pilot.json; fi
    if [[ -e "$ARCHLAB_OUTPUT/$receipt" ]]; then
        "$python" -m archlab.evaluation.inkling_reflection --verify "$kind" --output "$ARCHLAB_OUTPUT" \
            --checkpoint-dir "$ARCHLAB_CHECKPOINT_DIR" --step "$step"
    else
        "${trainer[@]}" "$@"
    fi
}
rc=0
stage "$pilot" pilot pilot "${args[@]}" || rc=$?
if ((rc == 0)); then
    stage "$first" wave train "${args[@]}" --resume "$ARCHLAB_CHECKPOINT_DIR/checkpoint-$pilot" --stop-after "$first" || rc=$?
fi
if [[ -e "$ARCHLAB_OUTPUT/first-wave.exit" ]] && ! cmp -s "$ARCHLAB_OUTPUT/first-wave.exit" <(printf '%d\n' "$rc"); then
    archive=$(mktemp -d "$ARCHLAB_OUTPUT/previous-reflection.XXXXXX")
    cp "$ARCHLAB_OUTPUT/first-wave.exit" "$archive/"
    if [[ -e "$ARCHLAB_OUTPUT/first-wave-reflection.json" ]]; then
        cp "$ARCHLAB_OUTPUT/first-wave-reflection.json" "$archive/"
    fi
fi
printf '%d\n' "$rc" > "$ARCHLAB_OUTPUT/first-wave.exit.tmp"
mv "$ARCHLAB_OUTPUT/first-wave.exit.tmp" "$ARCHLAB_OUTPUT/first-wave.exit"
"$python" -m archlab.evaluation.inkling_reflection --output "$ARCHLAB_OUTPUT" \
    --checkpoint-dir "$ARCHLAB_CHECKPOINT_DIR" --step "$first"
stage "$last" wave train "${args[@]}" --resume "$ARCHLAB_CHECKPOINT_DIR/checkpoint-$first" --stop-after "$last"
