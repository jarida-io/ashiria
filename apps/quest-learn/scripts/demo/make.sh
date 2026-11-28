#!/usr/bin/env bash
# Records the demo video end to end (development only): the dev server with browser automation, each scene, then
# join.sh. The result is scripts/demo/out/ashiria-demo.mp4.
set -euo pipefail
cd "$(dirname "$0")/../.."
npx iwsdk dev up --ai-mode agent --allow-browser-automation --timeout 120000 >/dev/null
npx iwsdk runtime wait --timeout 90000 >/dev/null
# The intro starts from the start page, so begin from a fresh load.
npx iwsdk browser reload >/dev/null
sleep 6
report='let d="";process.stdin.on("data",(c)=>(d+=c)).on("end",()=>{const j=JSON.parse(d);
  if(!j.ok){console.error(j.error.message);process.exit(1)}
  const r=j.data.result;console.log(`${r.scene}: ${r.seconds.toFixed(1)} s`,JSON.stringify(r.result))})'
for scene in intro letter everyday phrase free progress; do
  echo "$scene" > scripts/demo/.scene
  npx iwsdk browser run scripts/demo/record.mjs --timeout 109000 | node -e "$report"
done
scripts/demo/join.sh
