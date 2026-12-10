#!/usr/bin/env bash
set -euo pipefail

# Build & bundle a self-contained Cadent.app (pure native Rust + C++/Metal + ObjC, zero Swift/Electron).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/Cadent.app"
CONTENTS="$APP/Contents"
MACOS="$CONTENTS/MacOS"
FRAMEWORKS="$CONTENTS/Frameworks"
RESOURCES="$CONTENTS/Resources"

LLAMA_PREFIX="${CADENT_LLAMA_PREFIX:-${HOMEBREW_PREFIX:-/opt/homebrew}}"
LLAMA_LIB_DIR="$LLAMA_PREFIX/lib"

echo "==> Building Cadent release binary (llama prefix: $LLAMA_PREFIX)..."
cd "$ROOT"
export MACOSX_DEPLOYMENT_TARGET=14.0
cargo build --release

echo "==> Assembling $APP..."
rm -rf "$APP"
mkdir -p "$MACOS" "$FRAMEWORKS" "$RESOURCES"
cp "$ROOT/target/release/cadent" "$MACOS/cadent"
chmod u+w "$MACOS/cadent"
if [[ -f "$ROOT/assets/AppIcon.icns" ]]; then
  cp "$ROOT/assets/AppIcon.icns" "$RESOURCES/AppIcon.icns"
fi

# Resolve a non-system Mach-O dependency path (either absolute or @rpath/...) to an on-disk file.
resolve_lib_path() {
  local dep="$1"
  local base
  base="$(basename "$dep")"
  if [[ "$dep" == @* ]]; then
    for cand in \
      "$LLAMA_LIB_DIR/$base" \
      "/opt/homebrew/lib/$base" \
      "/opt/homebrew/opt/ggml/lib/$base" \
      "/opt/homebrew/opt/llama.cpp/lib/$base" \
      "/opt/homebrew/opt/libomp/lib/$base"
    do
      if [[ -e "$cand" ]]; then
        echo "$cand"
        return 0
      fi
    done
    return 1
  elif [[ -e "$dep" ]]; then
    echo "$dep"
    return 0
  fi
  return 1
}

# List non-system LC_LOAD_DYLIB dependencies (excluding self LC_ID_DYLIB).
list_non_system_deps() {
  local bin="$1"
  local self_id=""
  self_id="$(otool -D "$bin" 2>/dev/null | sed -n '2p' | awk '{print $1}' || true)"
  otool -L "$bin" | tail -n +2 | awk '{print $1}' | while IFS= read -r dep; do
    [[ -z "$dep" ]] && continue
    [[ -n "$self_id" && "$dep" == "$self_id" ]] && continue
    case "$dep" in
      /System/*|/usr/lib/*) continue ;;
      *) echo "$dep" ;;
    esac
  done
}

# 1. Fixed-point copy of every non-system dylib (dereferencing symlinks so zero dangling Homebrew links exist).
echo "==> Bundling dynamic libraries into Contents/Frameworks..."
bundle_deps_once() {
  local added=0
  local targets=("$MACOS/cadent")
  shopt -s nullglob
  for f in "$FRAMEWORKS"/*.dylib "$FRAMEWORKS"/*.so; do
    targets+=("$f")
  done
  shopt -u nullglob

  for bin in "${targets[@]}"; do
    while IFS= read -r dep; do
      [[ -z "$dep" ]] && continue
      local base
      base="$(basename "$dep")"
      if [[ ! -f "$FRAMEWORKS/$base" ]]; then
        local src
        if ! src="$(resolve_lib_path "$dep")"; then
          echo "error: could not locate dependency '$dep' required by '$bin'" >&2
          exit 1
        fi
        cp -L "$src" "$FRAMEWORKS/$base"
        chmod 755 "$FRAMEWORKS/$base"
        added=1
      fi
    done < <(list_non_system_deps "$bin")
  done
  return $added
}

while true; do
  if bundle_deps_once; then
    break
  fi
done

# 2. If libggml was built with GGML_BACKEND_DL=ON (e.g. Homebrew ggml), also bundle its .so backend plugins
#    and pull any transitive deps (like libomp.dylib) they reference.
shopt -s nullglob
metal_dylibs=("$FRAMEWORKS"/libggml-metal*.dylib)
if [[ ${#metal_dylibs[@]} -eq 0 ]]; then
  for plug_dir in \
    "$LLAMA_PREFIX/libexec" \
    "$LLAMA_PREFIX/opt/ggml/libexec" \
    "$LLAMA_PREFIX"/Cellar/ggml/*/libexec
  do
    if [[ -d "$plug_dir" ]]; then
      for so in "$plug_dir"/libggml-*.so; do
        base="$(basename "$so")"
        if [[ ! -f "$FRAMEWORKS/$base" ]]; then
          cp -L "$so" "$FRAMEWORKS/$base"
          chmod 755 "$FRAMEWORKS/$base"
        fi
      done
    fi
  done
  while true; do
    if bundle_deps_once; then
      break
    fi
  done
fi
shopt -u nullglob

# 3. Rewrite install names, dependency paths, and RPATHs so zero build-host paths remain.
rewrite_rpaths() {
  local bin="$1"
  local want_rpath="$2"
  local has_want=0
  while IFS= read -r rp; do
    [[ -z "$rp" ]] && continue
    if [[ "$rp" == "$want_rpath" ]]; then
      has_want=1
    else
      install_name_tool -delete_rpath "$rp" "$bin"
    fi
  done < <(otool -l "$bin" | awk '/cmd LC_RPATH/{f=1} f && /path /{print $2; f=0}')
  if [[ $has_want -eq 0 ]]; then
    install_name_tool -add_rpath "$want_rpath" "$bin"
  fi
}

rewrite_binary_deps() {
  local bin="$1"
  while IFS= read -r dep; do
    [[ -z "$dep" ]] && continue
    local base target
    base="$(basename "$dep")"
    target="@rpath/$base"
    if [[ "$dep" != "$target" ]]; then
      install_name_tool -change "$dep" "$target" "$bin"
    fi
  done < <(list_non_system_deps "$bin")
}

rewrite_rpaths "$MACOS/cadent" "@executable_path/../Frameworks"
rewrite_binary_deps "$MACOS/cadent"

shopt -s nullglob
for lib in "$FRAMEWORKS"/*.dylib "$FRAMEWORKS"/*.so; do
  base="$(basename "$lib")"
  if [[ "$lib" == *.dylib ]]; then
    install_name_tool -id "@rpath/$base" "$lib"
  fi
  rewrite_rpaths "$lib" "@loader_path"
  rewrite_binary_deps "$lib"
done
shopt -u nullglob

# 4. Verify zero build-host (/opt/homebrew, /usr/local, /Users) paths leak into the app bundle.
echo "==> Verifying zero external library references..."
leaks=0
shopt -s nullglob
for bin in "$MACOS/cadent" "$FRAMEWORKS"/*.dylib "$FRAMEWORKS"/*.so; do
  if otool -L "$bin" | tail -n +2 | grep -E '(/opt/homebrew|/usr/local|/Users/)' >/dev/null; then
    echo "error: leaked external dylib reference in $bin:" >&2
    otool -L "$bin" | tail -n +2 | grep -E '(/opt/homebrew|/usr/local|/Users/)' >&2
    leaks=1
  fi
  if otool -l "$bin" | awk '/cmd LC_RPATH/{f=1} f && /path /{print $2; f=0}' | grep -E '(/opt/homebrew|/usr/local|/Users/)' >/dev/null; then
    echo "error: leaked external LC_RPATH in $bin" >&2
    leaks=1
  fi
done
shopt -u nullglob
if [[ $leaks -ne 0 ]]; then
  exit 1
fi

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
if [[ -z "$SIGN_ID" ]]; then
  SIGN_ID="-"
fi

echo "==> Codesigning $APP (identity: $SIGN_ID)..."
shopt -s nullglob
for lib in "$FRAMEWORKS"/*.dylib "$FRAMEWORKS"/*.so; do
  codesign --force --sign "$SIGN_ID" "$lib"
done
shopt -u nullglob
codesign --force --sign "$SIGN_ID" "$MACOS/cadent"
codesign --force --sign "$SIGN_ID" "$APP"
codesign --verify --deep --strict "$APP"

echo "Built $APP ($(du -sh "$APP" | awk '{print $1}'))"
echo "Bundled libraries:"
ls -lh "$FRAMEWORKS"
echo "Launch with: open \"$APP\""
