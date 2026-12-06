#!/usr/bin/env bash
# Build the Haru Client installer for the current platform.
# Run this on each target OS (macOS / Windows / Linux) separately.
set -euo pipefail

cd "$(dirname "$0")"

echo "=== Installing dependencies ==="
pip install -r client_requirements.txt pyinstaller

echo "=== Building with PyInstaller ==="
pyinstaller \
    --onefile \
    --windowed \
    --name "HaruClient" \
    --hidden-import=sphn \
    --hidden-import=sounddevice \
    --collect-all sphn \
    --collect-all sounddevice \
    haru_client.py

echo ""
echo "=== Build complete ==="
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "macOS app: dist/HaruClient.app (or dist/HaruClient for CLI)"
    echo "To make a .dmg: hdiutil create -volname HaruClient -srcfolder dist -ov -format UDZO HaruClient.dmg"
elif [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
    echo "Windows exe: dist\\HaruClient.exe"
else
    echo "Linux binary: dist/HaruClient"
fi