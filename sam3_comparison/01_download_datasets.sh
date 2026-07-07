#!/usr/bin/env bash
# Download Mip-NeRF360 (360_v2.zip, ships COLMAP poses) and extract the chosen
# object-centric scenes into $DATASET_ROOT/<scene>/{images,sparse/0,...}.
set -euo pipefail
source "$(dirname "$0")/config.sh"

ZIP="$DOWNLOAD_DIR/360_v2.zip"
URL="http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"

need=0
for s in $SCENES; do
  [ -f "$DATASET_ROOT/$s/sparse/0/cameras.bin" ] || need=1
done
if [ "$need" = "0" ]; then echo "[data] all requested scenes already present, skipping download"; exit 0; fi

if [ ! -s "$ZIP" ]; then
  echo "[data] downloading $URL  (~12 GB, resumable)"
  wget -c -q --show-progress -O "$ZIP" "$URL"
else
  echo "[data] reusing existing $ZIP"
fi

for s in $SCENES; do
  if [ -f "$DATASET_ROOT/$s/sparse/0/cameras.bin" ]; then echo "[data] $s already extracted"; continue; fi
  echo "[data] extracting $s"
  unzip -o -q "$ZIP" "$s/*" -d "$DATASET_ROOT"
done

echo "[data] ===== summary ====="
for s in $SCENES; do
  n=$(find "$DATASET_ROOT/$s/images" -maxdepth 1 -type f 2>/dev/null | wc -l)
  sp=$(ls "$DATASET_ROOT/$s/sparse/0" 2>/dev/null | tr '\n' ' ')
  echo "[data] $s: $n images | sparse/0: $sp"
done
echo "[data] DONE"
