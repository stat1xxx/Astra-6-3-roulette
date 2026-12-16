#!/usr/bin/env bash
# Strip container tags, encoder strings (x264 SEI, Lavc) without re-encoding the picture.
# Usage: ./clean_metadata.sh in.mp4 out.mp4
set -euo pipefail
ffmpeg -v error -y -i "$1" -map 0:v -map 0:a \
  -c:v copy -bsf:v filter_units=remove_types=6 \
  -c:a aac -b:a 160k -flags:a +bitexact \
  -map_metadata -1 -map_chapters -1 -fflags +bitexact -flags:v +bitexact \
  -movflags +faststart "$2"
