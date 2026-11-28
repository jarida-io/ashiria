#!/usr/bin/env bash
# Joins the recorded scenes (scripts/demo/out/<scene>.mp4) into one video with short crossfades and a silent audio
# track (some upload sites refuse video without audio).
set -euo pipefail
cd "$(dirname "$0")/out"
SCENES=(intro letter everyday phrase free progress)
FADE=0.4
inputs=() filter="" prev="[0:v]" offset=0
for i in "${!SCENES[@]}"; do
  inputs+=(-i "${SCENES[$i]}.mp4")
  d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "${SCENES[$i]}.mp4")
  if (( i > 0 )); then
    offset=$(echo "$offset - $FADE" | bc)
    filter+="${prev}[$i:v]xfade=transition=fade:duration=$FADE:offset=$offset[v$i];"
    prev="[v$i]"
  fi
  offset=$(echo "$offset + $d" | bc)
done
ffmpeg -v error -y "${inputs[@]}" -f lavfi -i anullsrc=r=48000:cl=stereo \
  -filter_complex "${filter%;}" -map "$prev" -map "${#SCENES[@]}:a" -shortest \
  -c:v libx264 -preset slow -crf 19 -pix_fmt yuv420p -movflags +faststart -c:a aac -b:a 96k ashiria-demo.mp4
ffprobe -v error -show_entries format=duration,size -of compact ashiria-demo.mp4
