#!/usr/bin/env bash
# Install Unsloth's prebuilt llama.cpp for Apple Silicon into
# <benchtest>/engines/llama-unsloth/ (nothing is written outside the repo).
#
# Why: Qwen3.8-Flash-Next's MTP draft head (unsloth/Qwen3.8-Flash-Next-GGUF,
# MTP/ folder) needs Unsloth's llama.cpp build; stock ggml-org llama.cpp
# loads the main model but refuses the draft head. Your Homebrew `llama`
# is left untouched; benchtest's llama.cpp row uses this copy instead
# (config: frameworks.llamacpp.llama_bin).
#
#   make llama-unsloth                      # pinned tag below
#   LLAMA_UNSLOTH_TAG=b11500-mix-xxxxxxx make llama-unsloth   # newer tag
#
# Releases: https://github.com/unslothai/llama.cpp/releases
set -euo pipefail

TAG="${LLAMA_UNSLOTH_TAG:-b11408-mix-1e24fc5}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/engines/llama-unsloth"
DL="$ROOT/engines/_dl"
ASSET="llama-$TAG-bin-macos-arm64.tar.gz"
BASE="https://github.com/unslothai/llama.cpp/releases/download/$TAG"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "This installs the macOS arm64 build; this machine is $(uname -s)/$(uname -m)." >&2
  exit 1
fi

mkdir -p "$DL"
echo "Downloading $ASSET ($TAG) …"
curl -fL --progress-bar -o "$DL/$ASSET" "$BASE/$ASSET"
curl -fsSL -o "$DL/sha256.json" "$BASE/llama-prebuilt-sha256.json"

# The checksum list is JSON; find the 64-hex digest recorded next to our
# file name wherever it sits in the structure. No digest = no install.
WANT="$(python3 - "$DL/sha256.json" "$ASSET" <<'PY'
import json, re, sys
data, name = json.load(open(sys.argv[1])), sys.argv[2]
hexre = re.compile(r"^[0-9a-fA-F]{64}$")
def digest_in(o):
    if isinstance(o, str):
        return o if hexre.match(o) else None
    if isinstance(o, dict):
        for v in o.values():
            d = digest_in(v)
            if d:
                return d
    return None
def find(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if name in str(k):
                d = digest_in(v)
                if d:
                    return d
        if any(isinstance(v, str) and name in v for v in o.values()):
            d = digest_in(o)
            if d:
                return d
        for v in o.values():
            d = find(v)
            if d:
                return d
    elif isinstance(o, list):
        for v in o:
            d = find(v)
            if d:
                return d
    return None
print(find(data) or "")
PY
)"
GOT="$(shasum -a 256 "$DL/$ASSET" | awk '{print $1}')"
if [ -z "$WANT" ]; then
  echo "No checksum for $ASSET in the release's sha256 list — not installing." >&2
  exit 1
fi
if [ "$(echo "$WANT" | tr A-F a-f)" != "$GOT" ]; then
  echo "Checksum mismatch for $ASSET (expected $WANT, got $GOT) — not installing." >&2
  exit 1
fi
echo "Checksum OK ($GOT)."

TMP="$DL/extract"
rm -rf "$TMP" && mkdir -p "$TMP"
tar -xzf "$DL/$ASSET" -C "$TMP"
SRV="$(find "$TMP" -type f -name llama-server -perm -u+x | head -1)"
if [ -z "$SRV" ]; then
  echo "llama-server not found in $ASSET — layout changed? Contents:" >&2
  find "$TMP" -maxdepth 3 >&2
  exit 1
fi
rm -rf "$DEST" && mkdir -p "$DEST"
# binaries and their dylibs live side by side; keep that folder intact
cp -R "$(dirname "$SRV")/." "$DEST/"
echo "$TAG" > "$DEST/VERSION"
rm -rf "$TMP" "$DL"

echo "Installed to engines/llama-unsloth/:"
"$DEST/llama-server" --version 2>&1 | head -2 || true
