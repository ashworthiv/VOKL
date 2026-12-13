#!/usr/bin/env bash
# Assemble dist/VOKL.app from the release binary.
#
#   ./scripts/bundle.sh              # native arch, ad-hoc signed
#   ./scripts/bundle.sh --universal  # aarch64 + x86_64 lipo'd
#                                    #   (needs: rustup target add x86_64-apple-darwin aarch64-apple-darwin)
#
# Signs with a Developer ID certificate if SIGN_ID is set, otherwise ad-hoc
# ("-"), which is enough to run the app on the machine that built it.
# The bundle only contains the app itself. Python tools and models are
# installed separately by scripts/setup.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

UNIVERSAL=0
for arg in "$@"; do
	case "$arg" in
		--universal) UNIVERSAL=1 ;;
		-h|--help) sed -n '2,11p' "$0"; exit 0 ;;
		*) echo "unknown flag: $arg" >&2; exit 2 ;;
	esac
done

APP="$ROOT/dist/VOKL.app"
MACOS="$APP/Contents/MacOS"
RES="$APP/Contents/Resources"
PLIST="$ROOT/macos/Info.plist"
ICON="$ROOT/macos/AppIcon.icns"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"

# Keep local paths (your home folder, cargo registry, this checkout) out of the
# binary's embedded source paths. rustc applies the last matching remap, so the
# more specific prefixes come after $HOME. CARGO_ENCODED_RUSTFLAGS (0x1f-separated)
# survives spaces in paths; any flags you already set are kept.
SEP=$'\x1f'
FLAGS="${CARGO_ENCODED_RUSTFLAGS:-}"
if [[ -z "$FLAGS" && -n "${RUSTFLAGS:-}" ]]; then
	read -r -a _user_flags <<<"$RUSTFLAGS"
	FLAGS="$(IFS="$SEP"; echo "${_user_flags[*]}")"
fi
for remap in \
	"$HOME=/home" \
	"${CARGO_HOME:-$HOME/.cargo}/registry/src=/cargo/registry/src" \
	"${CARGO_HOME:-$HOME/.cargo}/git/checkouts=/cargo/git" \
	"$ROOT=/vokl"; do
	FLAGS="${FLAGS:+$FLAGS$SEP}--remap-path-prefix=$remap"
done
export CARGO_ENCODED_RUSTFLAGS="$FLAGS"

echo "==> cleaning $APP"
rm -rf "$APP"
mkdir -p "$MACOS" "$RES"

if [[ "$UNIVERSAL" == "1" ]]; then
	echo "==> building universal (aarch64 + x86_64)"
	cargo build --release --target aarch64-apple-darwin
	cargo build --release --target x86_64-apple-darwin
	lipo -create -output "$MACOS/VOKL" \
		"$TARGET_DIR/aarch64-apple-darwin/release/vokl" \
		"$TARGET_DIR/x86_64-apple-darwin/release/vokl"
else
	echo "==> building native release"
	cargo build --release
	cp "$TARGET_DIR/release/vokl" "$MACOS/VOKL"
fi

echo "==> assembling bundle (version $VERSION)"
cp "$PLIST" "$APP/Contents/Info.plist"
plutil -replace CFBundleShortVersionString -string "$VERSION" "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"
cp "$ICON" "$RES/AppIcon.icns"
# License texts travel with the binary (embedded fonts, third-party notices).
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$RES/"
cp -R "$ROOT/LICENSES" "$RES/LICENSES"

if [[ -n "${SIGN_ID:-}" ]]; then
	echo "==> signing with $SIGN_ID (hardened runtime)"
	codesign --force --sign "$SIGN_ID" --options runtime --timestamp "$APP"
else
	echo "==> ad-hoc signing"
	codesign --force --sign - --timestamp=none "$APP"
fi

echo "==> verifying"
plutil -lint "$APP/Contents/Info.plist"
leaks="$(strings "$MACOS/VOKL" | grep -c -F "$HOME" || true)"
if [[ "$leaks" != "0" ]]; then
	# A distributable (signed) build must not carry local paths: fail it.
	# Local ad-hoc builds only warn.
	if [[ -n "${SIGN_ID:-}" ]]; then
		echo "error: $leaks string(s) in the binary contain $HOME; refusing to ship this build" >&2
		exit 1
	fi
	echo "warning: $leaks string(s) in the binary still contain $HOME" >&2
else
	echo "    no local home-folder paths embedded in the binary"
fi
codesign --verify --strict "$APP"
codesign -dv "$APP" 2>&1 | sed 's/^/    /'
file "$MACOS/VOKL"

echo "==> done: $APP"
echo "    Run it with:  open \"$APP\""
