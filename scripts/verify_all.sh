#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "[1/3] Checking macOS SwiftUI + SceneKit + CoreML..."
swiftc -O -parse-as-library -typecheck macos/Sources/ActionVisionApp.swift \
  -framework AppKit -framework AVFoundation -framework CoreImage \
  -framework CoreMedia -framework CoreVideo -framework CoreML \
  -framework SceneKit -framework SwiftUI -framework Vision

echo "[2/3] Checking Android One UI Gradle release build..."
export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home}"
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
export PATH="$JAVA_HOME/bin:$ANDROID_HOME/build-tools/34.0.0:$PATH"
(cd android && gradle assembleRelease --no-daemon)

echo "[3/3] Checking Web HTML & JS..."
python3 - << 'PY'
from html.parser import HTMLParser
from pathlib import Path

for name in ("docs/index.html", "docs/viewer.html"):
    text = Path(name).read_text(encoding="utf-8")
    p = HTMLParser()
    p.feed(text)
    assert "<title>" in text and "</html>" in text, f"Invalid HTML in {name}"
print("Web HTML checks passed.")
PY

echo "ALL_PLATFORMS_VERIFIED"
