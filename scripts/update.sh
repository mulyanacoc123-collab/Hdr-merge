#!/usr/bin/env bash
# Satu perintah di Codespace BARU:   bash scripts/update.sh HdrMerge_vX.zip
# Memasang JDK/Android SDK/Gradle bila belum ada, menerapkan zip, build, mengunggah APK ke Releases, lalu commit + push.
# (Opsional) simpan kunci debug lama sebagai Codespaces secret DEBUG_KEYSTORE_B64 agar APK bisa menimpa versi yang terpasang.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f "$HOME/.hdrenv" ] || bash scripts/setup.sh
if [ -n "${1:-}" ]; then
  rm -rf /tmp/up && mkdir /tmp/up && unzip -o -q "$1" -d /tmp/up
  rm -rf /tmp/up/HdrMerge/.github
  cp -a /tmp/up/HdrMerge/. .
fi
if [ -n "${DEBUG_KEYSTORE_B64:-}" ]; then mkdir -p ~/.android && echo "$DEBUG_KEYSTORE_B64" | base64 -d > ~/.android/debug.keystore; fi
bash scripts/build.sh
tag="v$(date +%Y%m%d-%H%M)"
gh release create "$tag" dist/HdrMerge-debug.apk --title "HdrMerge $tag" --notes "dari Codespace" && echo "APK ada di Releases: $tag"
git add -A && git commit -q -m "update $tag" && git push || true
echo "Selesai. Hapus Codespace ini bila sudah tidak dipakai (github.com/codespaces) agar penyimpanan tidak terpakai."
