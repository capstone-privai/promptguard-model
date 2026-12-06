#!/bin/bash
# Build runs/data/span-traj-combined-v6 (Trajectory-train-combined v6, the team's fourth training set) from its files
# (the data is not in Git): on Colab from Drive, on a local PC from TC6_SRC (the unzipped folder) or TC6_ZIP.
# The v1 split is built first (scripts/colab_prepare_traj_combined.sh, which checks its own sha256 and fingerprint);
# CredData, NoseyParker and infra-config groups keep it. prepare_traj_combined_v6.py checks the v6 files against the
# team's SHA256SUMS.
# On Drive, either the folder Trajectory-train-combined-v6 (as the team hands it over) or a zip of it, anywhere within
# four levels of My Drive (promptguard-runs/ first).
set -euo pipefail
OUT=runs/data/span-traj-combined-v6
[ -d "$OUT" ] && { echo "$OUT exists"; exit 0; }
bash scripts/colab_prepare_traj_combined.sh
DRIVE=${DRIVE_DIR:-/content/drive/MyDrive/promptguard-runs}
SRC=${TC6_SRC:-}
if [ -z "$SRC" ] && [ -f "$DRIVE/Trajectory-train-combined-v6/sessions_train.jsonl" ]; then SRC=$DRIVE/Trajectory-train-combined-v6; fi
if [ -z "$SRC" ] && [ -z "${TC6_ZIP:-}" ] && [ -d /content/drive/MyDrive ]; then
  found=$(find /content/drive/MyDrive -maxdepth 5 -path '*Trajectory-train-combined-v6*/sessions_train.jsonl' 2>/dev/null | head -1)
  [ -n "$found" ] && SRC=$(dirname "$found")
fi
if [ -z "$SRC" ]; then
  ZIP=${TC6_ZIP:-$DRIVE/Trajectory-train-combined-v6.zip}
  if [ ! -f "$ZIP" ] && [ -d /content/drive/MyDrive ]; then
    ZIP=$(find /content/drive/MyDrive -maxdepth 4 -name 'Trajectory-train-combined-v6*.zip' 2>/dev/null | head -1)
  fi
  test -n "$ZIP" && test -f "$ZIP" || { echo "Trajectory-train-combined-v6 not found: upload the folder or its zip to Drive promptguard-runs, or set TC6_SRC / TC6_ZIP" >&2; exit 1; }
  if [ -d /content ]; then U=/content/traj-combined-v6; else U=runs/traj-combined-v6-src; fi
  rm -rf "$U" && mkdir -p "$U" && unzip -q "$ZIP" -d "$U" -x '__MACOSX/*'
  SRC=$(dirname "$(find "$U" -name sessions_train.jsonl | head -1)")
fi
echo "v6 data: $SRC"
# Copy to the runtime disk first: reading 240 MB through the Drive mount line by line is slow.
if [ -d /content ] && [[ "$SRC" == /content/drive/* ]]; then
  rm -rf /content/traj-combined-v6-src && cp -r "$SRC" /content/traj-combined-v6-src && SRC=/content/traj-combined-v6-src
fi
PYTHONPATH=src python scripts/prepare_traj_combined_v6.py --src "$SRC" | python -c "
import json, sys
m = json.loads(sys.stdin.read())
print('split', json.dumps({k: (v['records'], v['gold_spans']) for k, v in m['composition'].items()}))
print('units linking different splits', m['units_linking_different_splits'], '| weak groups not in CredData', len(m['weak_groups_not_in_creddata']))
print('split fingerprint', m['fingerprint'])"
