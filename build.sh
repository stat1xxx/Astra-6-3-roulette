#!/usr/bin/env bash
# Full build: render video, synthesize score, mix with room sound, strip metadata.
# Usage: ./build.sh source_4k.mp4
set -euo pipefail
SRC="$1"
python3 roulette.py "$SRC" render.mp4
python3 music.py
ffmpeg -v error -y -i render.mp4 -i music.wav -ss 19 -t 14.3 -i "$SRC" \
  -filter_complex "[2:a]volume=1.5,apad[amb];[1:a][amb]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]" \
  -map 0:v -map "[a]" -c:v copy -c:a aac -b:a 192k -shortest mixed.mp4
./clean_metadata.sh mixed.mp4 astra_6_3_roulette.mp4
rm -f render.mp4 mixed.mp4
echo "done: astra_6_3_roulette.mp4"
