#!/usr/bin/env bash
set -euo pipefail

# Build & bundle Cadent.app (pure native Rust + C++/Metal + ObjC, zero Swift/Electron).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/Cadent.app"
CONTENTS="$APP/Contents"
MACOS="$CONTENTS/MacOS"
FRAMEWORKS="$CONTENTS/Frameworks"
RESOURCES="$CONTENTS/Resources"

echo "==> Building Cadent release binary..."
cd "$ROOT"
cargo build --release

echo "==> Assembling $APP..."
rm -rf "$APP"
mkdir -p "$MACOS" "$FRAMEWORKS" "$RESOURCES"
cp "$ROOT/target/release/cadent" "$MACOS/cadent"
if [[ -f "$ROOT/assets/AppIcon.icns" ]]; then
  cp "$ROOT/assets/AppIcon.icns" "$RESOURCES/AppIcon.icns"
fi

# Bundle Homebrew llama.cpp + ggml dylibs so Cadent.app is self-contained
for lib in /opt/homebrew/lib/libllama*.dylib /opt/homebrew/lib/libggml*.dylib; do
  if [[ -f "$lib" && ! -L "$lib" ]]; then
    cp -f "$lib" "$FRAMEWORKS/"
  elif [[ -L "$lib" ]]; then
    cp -a "$lib" "$FRAMEWORKS/"
  fi
done
install_name_tool -add_rpath "@executable_path/../Frameworks" "$MACOS/cadent" 2>/dev/null || true

cat > "$CONTENTS/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>Cadent</string>
  <key>CFBundleDisplayName</key>
  <string>Cadent</string>
  <key>CFBundleIdentifier</key>
  <string>com.kaimorales.cadent</string>
  <key>CFBundleVersion</key>
  <string>0.1.0</string>
  <key>CFBundleShortVersionString</key>
  <string>0.1.0</string>
  <key>CFBundleExecutable</key>
  <string>cadent</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSMicrophoneUsageDescription</key>
  <string>Cadent captures microphone audio locally to transcribe your speech into text.</string>
  <key>NSSpeechRecognitionUsageDescription</key>
  <string>Cadent can optionally use Apple's on-device speech recognizer for local dictation.</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

SIGN_ID="${CADENT_CODESIGN_ID:-}"
if [[ -z "$SIGN_ID" ]]; then
  SIGN_ID="$(security find-identity -v -p codesigning 2>/dev/null | awk -F'"' '/Cadent Dev|Apple Development/{print $2; exit}' || true)"
fi
if [[ -n "$SIGN_ID" ]]; then
  echo "==> Codesigning $APP with \"$SIGN_ID\"..."
  codesign --force --deep --sign "$SIGN_ID" "$APP"
else
  echo "==> Ad-hoc codesigning $APP..."
  codesign --force --deep --sign - "$APP"
fi

echo "Built $APP ($(du -sh "$APP" | awk '{print $1}'))"
echo "Launch with: open \"$APP\""
