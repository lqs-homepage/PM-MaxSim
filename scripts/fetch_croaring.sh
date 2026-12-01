#!/usr/bin/env bash
set -euo pipefail
DEST="${1:-src/third_party/CRoaring}"
mkdir -p "$DEST"
if [ ! -f "$DEST/roaring.c" ]; then
  echo "Fetching official CRoaring v4.2.1 amalgamation into $DEST ..."
  curl -sSL https://github.com/RoaringBitmap/CRoaring/releases/download/v4.2.1/roaring.c -o "$DEST/roaring.c"
  curl -sSL https://github.com/RoaringBitmap/CRoaring/releases/download/v4.2.1/roaring.h -o "$DEST/roaring.h"
  curl -sSL https://github.com/RoaringBitmap/CRoaring/releases/download/v4.2.1/roaring.hh -o "$DEST/roaring.hh"
fi
echo "CRoaring ready at $DEST"
