#!/bin/bash

set -euo pipefail

BASE_URL="http://livecell-dataset.s3.eu-central-1.amazonaws.com/LIVECell_dataset_2021"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$PROJ_ROOT/data"

mkdir -p $DATA_DIR

# Download and unzip images

echo "Downloading images..."
curl -fL -C - --progress-bar \
    -o $DATA_DIR/images.zip \
    "$BASE_URL/images.zip"

echo "Unzipping..."
unzip -qn "$DATA_DIR/images.zip" -d "$DATA_DIR"
rm "$DATA_DIR/images.zip"

# Download annotations

for split in train val test; do
    echo "Downloading annotations: $split"
    curl -fL -C - --progress-bar \
        -o "$DATA_DIR/livecell_coco_${split}.json" \
        "$BASE_URL/annotations/LIVECell/livecell_coco_${split}.json"
done

echo "Done. Contents of $DATA_DIR:"
ls "$DATA_DIR"
