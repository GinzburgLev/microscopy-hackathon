#!/usr/bin/env bash
# Download the 9 annotated TEM image pairs (18 NeXus files, ~65 MB) from the challenge's NOMAD project.
set -euo pipefail
B=https://nomad.physik.hu-berlin.de/backend/api/v1/uploads/NE1mfyAZTMGXYMzBg_bhCQ/raw/TEM_nxs_files
DEST=${1:-data/TEM_nxs_files}
mkdir -p "$DEST"
for n in 05 11 17 26 28 38 39 44 46; do
  m=Basallamina; [ "$n" = 28 ] && m=Basallmina          # 28 is spelled differently on NOMAD
  for f in "Os80_IIb_${n}.nxs" "Os80_IIb_${n}_${m}.nxs"; do
    [ -s "$DEST/$f" ] || curl -fsS -o "$DEST/$f" "$B/$f"
  done
done
echo "done: $(ls "$DEST" | wc -l) files in $DEST"
