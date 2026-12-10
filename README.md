# HDR Merge
Android app (Jetpack Compose + Python via Chaquopy). Two jobs:
1. **Merge frame**: N DNG (RAW10, bracket) -> HDR DNG linear (raw hasil merge) and/or JPEG hasil proses.
2. **Studio DNG -> JPEG**: pick a merged HDR DNG (or continue right after a merge). The studio shows a live preview while you move the sliders (light, colour, detail); tap the picture for a 100% window; then save the JPEG.
Output: Download/HdrMerge/. The algorithm is in app/src/main/python (hdr_merge.py, hdr_render.py), the same code that was tested on the OnePlus 8 frames.

Build in a Codespace:  bash scripts/setup.sh   (sekali)   then   bash scripts/build.sh
