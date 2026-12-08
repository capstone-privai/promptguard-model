#!/bin/bash
# Train the two models chosen for Trajectory-train-combined v6 (the team's fourth training set: CredData, NoseyParker,
# infra-config, CredData weak values and novel files; label policy A) one after another on a Colab GPU runtime (or a
# local PC with DRIVE_DIR and the data set, see scripts/colab_prepare_traj_combined_v6.sh):
#
#   bash scripts/colab_v6_all.sh [STEP ...]        # default: every step below, in this order
#
#   v6-mmbert-base             span model, mmBERT-base, resumable across runtimes (scripts/colab_token_span.sh)
#   verifier-prepare           detector candidates on the v6 span rows (CPU; scripts/colab_verifier.sh prepare v6)
#   verifier-v6-mmbert-small   verifier, mmBERT-small, then the validation policy comparison
#
# The span model goes first: during its training Drive holds its checkpoint (~3.7 GB) and best epoch (~1.2 GB), and
# the 15 GB Drive has room for those or for the verifier's files, not for both. The notebook must run
# google.colab.auth.authenticate_user() before starting the chain (old checkpoints are deleted through the Drive API).
#
# The same chain as scripts/colab_tc_all.sh (v1) with the v6 data, configs and Drive folders. A finished step is
# skipped, so after a runtime reset the same command carries on; the span step resumes from its last finished epoch
# (about 3.2 hours each on a T4, 4 epochs). A failed step does not stop the next one; failures are listed at the end,
# followed by the validation counts of every finished step. Each finished model is packed as a models/ bundle with
# float16 weights (scripts/half_bundle.py; validation is rescored with both copies) in $DRIVE/publish-v6/<name>.tar.
#
# Drive promptguard-runs/ needs CredData-trajectory.zip, NoseyParker-trajectory.zip, Trajectory-train-combined.zip (the
# v1 split the earlier sources keep) and the Trajectory-train-combined-v6 folder or zip.
# Validation only: no step scores a test split.
set -uo pipefail
DRIVE=${DRIVE_DIR:-/content/drive/MyDrive/promptguard-runs}
export DRIVE_DIR=$DRIVE PYTHONPATH=src USE_TF=0
ALL=(v6-mmbert-base verifier-prepare verifier-v6-mmbert-small)
steps=("$@"); [ ${#steps[@]} -gt 0 ] || steps=("${ALL[@]}")
for s in "${steps[@]}"; do
  printf '%s\n' "${ALL[@]}" | grep -qx -- "$s" || { echo "unknown step: $s" >&2; exit 2; }
done
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no GPU: stop here, do not train on CPU')" || exit 1

finished() {
  case $1 in
    verifier-prepare) [ -f "$DRIVE/data-verifier-traj-combined-v6/analysis.json" ] ;;
    verifier-v6-mmbert-small) [ -s "$DRIVE/verifier-traj-combined-v6-mmbert-small/system_validation.json" ] ;;
    v6-mmbert-base) [ -f "$DRIVE/token-span-traj-combined-v6-mmbert-base/selection.json" ] ;;
  esac
}

run() {
  case $1 in
    verifier-prepare) bash scripts/colab_verifier.sh prepare v6 ;;
    verifier-v6-mmbert-small)
      bash scripts/colab_verifier.sh prepare v6 || return
      [ -f "$DRIVE/verifier-traj-combined-v6-mmbert-small/model/bundle.json" ] \
        || bash scripts/colab_verifier.sh train v6-mmbert-small || return
      bash scripts/colab_verifier.sh system v6-mmbert-small
      ;;
    v6-mmbert-base) bash scripts/colab_token_span.sh v6-mmbert-base ;;
  esac
}

PUB=$DRIVE/publish-v6
publish() {
  local name src check
  case $1 in
    verifier-v6-mmbert-small) name=verifier-traj-combined-v6-mmbert-small ;;
    v6-mmbert-base) name=span-traj-combined-v6-mmbert-base ;;
    *) return 0 ;;
  esac
  [ -f "$PUB/$name.tar" ] && return 0
  case $1 in  # the validation data the check needs (a fresh runtime after a reset has none)
    v6-*) bash scripts/colab_prepare_traj_combined_v6.sh > /dev/null || return
      src=/content/full-$1; rm -rf "$src"
      # The chosen epoch is on Drive, or, when this runtime trained it, still on the runtime's disk.
      run=$DRIVE/token-span-traj-combined-v6-${1#v6-}
      e=$(python -c "import json; print(json.load(open('$run/selection.json'))['selected']['epoch'])") || return
      local_run=${LOCAL_RUNS:-/content/runs}/token-span/traj-combined-v6-${1#v6-}
      [ -d "$run/epoch-$e" ] || run=$local_run
      python scripts/export_token_span_bundle.py --run "$run" --out "$src" || return
      check=(--check-span runs/data/span-traj-combined-v6/validation.jsonl) ;;
    verifier-*) bash scripts/colab_verifier.sh prepare v6 > /dev/null || return
      src=$DRIVE/verifier-traj-combined-v6-mmbert-small/model
      check=(--check-verifier runs/data/verifier-traj-combined-v6/ambiguous/candidates.jsonl.gz) ;;
  esac
  rm -rf "/content/pub/$name" && mkdir -p /content/pub "$PUB"
  python scripts/half_bundle.py --src "$src" --out "/content/pub/$name" "${check[@]}" --device cuda || return
  tar -cf "$PUB/$name.tar.tmp" -C /content/pub "$name" && mv "$PUB/$name.tar.tmp" "$PUB/$name.tar"
  echo "published $PUB/$name.tar ($(du -h "$PUB/$name.tar" | cut -f1))"
}

failed=()
for s in "${steps[@]}"; do
  if finished "$s"; then echo "== $s: finished, skipped"
  else
    echo "== $s  ($(date -u +%FT%TZ))"
    run "$s" || { failed+=("$s"); echo "!! $s failed" >&2; continue; }
  fi
  publish "$s" || { failed+=("publish $s"); echo "!! publishing $s failed" >&2; }
done
echo "failed steps: ${failed[*]:-none}"

# Validation counts of every finished step (no text, no values; test files are not read).
python - "$DRIVE" <<'EOF'
import json, os, sys
drive = sys.argv[1]
keys = ('threshold', 'tp', 'fp', 'fn', 'precision', 'recall', 'f2')
short = lambda m: {k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in keys if k in m}
path = f'{drive}/token-span-traj-combined-v6-mmbert-base/selection.json'
if os.path.exists(path):
    s = json.load(open(path))
    for h in s['history']:
        mark = '*' if h['epoch'] == s['selected']['epoch'] else ' '
        print(f"== span v6-mmbert-base epoch {h['epoch']}{mark} loss {round(h['loss'], 5)}", json.dumps(short(h['selected'])),
              json.dumps({n: short(v) for n, v in h.get('by_source', {}).items()}))
else:
    print('== span v6-mmbert-base: not finished')
path = f'{drive}/verifier-traj-combined-v6-mmbert-small/system_validation.json'
if os.path.exists(path) and os.path.getsize(path):
    s = json.load(open(path))
    pick = lambda d: {p: {k: d[p][k] for k in ('masked', 'false_masks', 'gold_reached', 'precision', 'recall', 'f2')}
                      for p in ('union', 'strong_only', 'strong_verifier')}
    print(f'== verifier v6-mmbert-small threshold {round(s["threshold"], 4)}', json.dumps(pick(s)))
    for n, d in s.get('by_source', {}).items():
        print(f'   {n}', json.dumps(pick(d)))
else:
    print('== verifier v6-mmbert-small: not finished')
EOF
[ ${#failed[@]} -eq 0 ]
