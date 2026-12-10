#!/usr/bin/env bash
# Build the debug APK -> dist/HdrMerge-debug.apk   (full log in dist/build.log)
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f "$HOME/.hdrenv" ] && source "$HOME/.hdrenv" || { echo "jalankan dulu: bash scripts/setup.sh"; exit 1; }
[ -x ./gradlew ] || { echo "gradlew belum ada: jalankan bash scripts/setup.sh"; exit 1; }
mkdir -p dist
./gradlew --no-daemon --console=plain assembleDebug 2>&1 | tee dist/build.log | tail -n 40
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo; echo "== PENYEBAB =="; grep -n -B2 -A8 -E "What went wrong|^e: |ERROR:|No matching" dist/build.log | head -50
  echo; echo "BUILD GAGAL. Kirim 40 baris terakhir di atas (atau dist/build.log) ke Claude."; exit 1
fi
cp app/build/outputs/apk/debug/app-debug.apk dist/HdrMerge-debug.apk
echo; echo "BUILD BERHASIL:"; ls -la dist/HdrMerge-debug.apk
echo "Unduh: klik kanan dist/HdrMerge-debug.apk di Explorer Codespace -> Download   (atau: bash scripts/serve.sh)"
