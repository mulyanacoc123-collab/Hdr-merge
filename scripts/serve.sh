#!/usr/bin/env bash
# Serve dist/ on port 8000 so the APK can be downloaded from the phone browser via the forwarded port (Ctrl+C to stop).
cd "$(dirname "$0")/../dist" && python3 -m http.server 8000
