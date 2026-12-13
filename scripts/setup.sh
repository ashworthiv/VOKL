#!/usr/bin/env bash
# Install everything VOKL needs to run on a Mac with Apple Silicon.
#
#   ./scripts/setup.sh                    # ffmpeg, audio-separator, rvc-fast + its models
#   ./scripts/setup.sh --with-rvc-cli     # also the optional PyTorch engine (non-commercial license)
#   ./scripts/setup.sh --help
#
# Safe to re-run: every step checks what is already there and skips it.
#
# Everything goes into one folder that VOKL looks in automatically:
#   $VOKL_HOME/runtime      (default VOKL_HOME: ~/Library/Application Support/VOKL)
# Set VOKL_HOME to install somewhere else; launch VOKL with the same VOKL_HOME
# (or point Settings at the tools) so it finds them. Nothing is installed into
# your global Python.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Versions VOKL is tested with. audio-separator must be the pip release (the
# Homebrew formula is older and has no Roformer models).
AUDIO_SEPARATOR_VERSION="0.41.0"
RVC_CLI_REPO="https://github.com/blaisewf/rvc-cli.git"
RVC_CLI_COMMIT="e57f1e7ace007c0164f7e33417301dfde2bb417d"

WITH_RVC_CLI=0
SKIP_MODELS=0
ASSUME_YES=0

usage() {
	cat <<'EOF'
Usage: scripts/setup.sh [options]

Installs into $VOKL_HOME/runtime (default ~/Library/Application Support/VOKL/runtime):
  - ffmpeg (via Homebrew, if not already installed)
  - a Python virtual environment with audio-separator and the bundled rvc-fast engine
  - rvc-fast's pitch and content models (rvc-fast download all)

Options:
  --with-rvc-cli   Also install the optional rvc-cli PyTorch engine.
                   rvc-cli is licensed CC BY-NC 4.0: NON-COMMERCIAL use only.
  --skip-models    Do not download model weights (about 700 MB).
  --yes            Do not ask for confirmation (accepts the rvc-cli license notice).
  -h, --help       Show this help.

Environment:
  VOKL_HOME        Data folder to install into (default ~/Library/Application Support/VOKL).
  VOKL_PYTHON      Python interpreter to build the venv with (3.10 or 3.11 recommended).
EOF
}

for arg in "$@"; do
	case "$arg" in
		--with-rvc-cli) WITH_RVC_CLI=1 ;;
		--skip-models) SKIP_MODELS=1 ;;
		--yes|-y) ASSUME_YES=1 ;;
		-h|--help) usage; exit 0 ;;
		*) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
	esac
done

VOKL_HOME="${VOKL_HOME:-$HOME/Library/Application Support/VOKL}"
RUNTIME="$VOKL_HOME/runtime"
VENV="$RUNTIME/venv"
MODELS="$RUNTIME/models"
RVC_CLI_DIR="$RUNTIME/rvc-cli"

say()  { printf '\n==> %s\n' "$*"; }
ok()   { printf '    ok: %s\n' "$*"; }
warn() { printf '    warning: %s\n' "$*" >&2; }
die()  { printf '\nerror: %s\n' "$*" >&2; exit 1; }

# ── Platform ────────────────────────────────────────────────────────────────
say "Checking platform"
[[ "$(uname -s)" == "Darwin" ]] || die "VOKL is a macOS app; this script only supports macOS."
if [[ "$(uname -m)" != "arm64" ]]; then
	warn "this is not an Apple Silicon Mac. Everything will run on the CPU and be much slower."
fi
ok "macOS $(sw_vers -productVersion) on $(uname -m)"
ok "installing into: $RUNTIME"

find_brew() {
	if command -v brew >/dev/null 2>&1; then command -v brew; return; fi
	for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
		[[ -x "$b" ]] && { echo "$b"; return; }
	done
	return 1
}

# ── ffmpeg ──────────────────────────────────────────────────────────────────
say "ffmpeg"
FFMPEG=""
for c in "$(command -v ffmpeg 2>/dev/null || true)" /opt/homebrew/bin/ffmpeg /usr/local/bin/ffmpeg; do
	if [[ -n "$c" && -x "$c" ]]; then FFMPEG="$c"; break; fi
done
if [[ -n "$FFMPEG" ]]; then
	ok "found $FFMPEG"
else
	BREW="$(find_brew)" || die "ffmpeg is missing and Homebrew is not installed.
  Install Homebrew from https://brew.sh, then re-run this script
  (or install ffmpeg any other way and set its path in VOKL > Settings)."
	echo "    installing ffmpeg with Homebrew (this can take a few minutes)..."
	"$BREW" install ffmpeg
	FFMPEG="$("$BREW" --prefix)/bin/ffmpeg"
	[[ -x "$FFMPEG" ]] || die "Homebrew finished but ffmpeg was not found at $FFMPEG"
	ok "installed $FFMPEG"
fi

# ── Python ──────────────────────────────────────────────────────────────────
# audio-separator needs >= 3.10. 3.11 is the sweet spot for wheel availability
# (rvc-cli's pinned dependencies have no 3.12+ wheels).
python_ok() {
	"$1" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' >/dev/null 2>&1
}

find_python() {
	if [[ -n "${VOKL_PYTHON:-}" ]]; then echo "$VOKL_PYTHON"; return; fi
	local v c
	for v in 3.11 3.10 3.12; do
		for c in "$(command -v "python$v" 2>/dev/null || true)" \
			"/opt/homebrew/bin/python$v" "/usr/local/bin/python$v" \
			"/Library/Frameworks/Python.framework/Versions/$v/bin/python$v"; do
			if [[ -n "$c" && -x "$c" ]] && python_ok "$c"; then echo "$c"; return; fi
		done
	done
	return 1
}

say "Python"
if [[ -n "${VOKL_PYTHON:-}" ]] && ! python_ok "$VOKL_PYTHON"; then
	die "VOKL_PYTHON=$VOKL_PYTHON is not a working Python 3.10-3.12"
fi
if ! PYTHON="$(find_python)"; then
	BREW="$(find_brew)" || die "Python 3.10-3.12 not found and Homebrew is not installed.
  Install Python 3.11 (https://www.python.org/downloads/ or 'brew install python@3.11') and re-run,
  or set VOKL_PYTHON=/path/to/python3.11."
	echo "    installing Python 3.11 with Homebrew..."
	"$BREW" install python@3.11
	PYTHON="$("$BREW" --prefix)/bin/python3.11"
	python_ok "$PYTHON" || die "could not find Python 3.11 after installing it"
fi
ok "using $PYTHON ($("$PYTHON" --version 2>&1))"

# rvc-cli pins packages (faiss-cpu 1.7.3, matplotlib 3.7.2, ...) that have no
# Apple Silicon wheels for Python 3.12+, so its venv needs 3.10 or 3.11.
python_cli_ok() {
	"$1" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 11) else 1)' >/dev/null 2>&1
}
RVC_CLI_PYTHON=""
if [[ "$WITH_RVC_CLI" == "1" ]]; then
	if python_cli_ok "$PYTHON"; then
		RVC_CLI_PYTHON="$PYTHON"
	else
		for v in 3.11 3.10; do
			for c in "$(command -v "python$v" 2>/dev/null || true)" "/opt/homebrew/bin/python$v" \
				"/usr/local/bin/python$v" "/Library/Frameworks/Python.framework/Versions/$v/bin/python$v"; do
				if [[ -n "$c" && -x "$c" ]] && python_cli_ok "$c"; then RVC_CLI_PYTHON="$c"; break 2; fi
			done
		done
	fi
	[[ -n "$RVC_CLI_PYTHON" ]] || die "--with-rvc-cli needs Python 3.10 or 3.11 (rvc-cli's pinned packages have
  no Apple Silicon wheels for 3.12+). Install one with 'brew install python@3.11' and re-run."
	ok "rvc-cli will use $RVC_CLI_PYTHON ($("$RVC_CLI_PYTHON" --version 2>&1))"
fi

# ── Virtual environment ─────────────────────────────────────────────────────
say "Python environment ($VENV)"
# All checks passed. From here on files are written under $RUNTIME (earlier
# steps may only have installed ffmpeg or Python through Homebrew).
mkdir -p "$RUNTIME" "$MODELS"
if [[ -x "$VENV/bin/python" ]] && python_ok "$VENV/bin/python"; then
	ok "reusing existing environment"
else
	rm -rf "$VENV"
	"$PYTHON" -m venv "$VENV"
	ok "created"
fi
PIP=("$VENV/bin/python" -m pip --disable-pip-version-check)
"${PIP[@]}" install --quiet --upgrade pip wheel

# ── audio-separator ─────────────────────────────────────────────────────────
say "audio-separator $AUDIO_SEPARATOR_VERSION (stem separation)"
installed="$("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("audio-separator"))' 2>/dev/null || true)"
if [[ "$installed" == "$AUDIO_SEPARATOR_VERSION" ]]; then
	ok "already installed"
else
	"${PIP[@]}" install "audio-separator[cpu]==$AUDIO_SEPARATOR_VERSION"
	ok "installed"
fi
[[ -x "$VENV/bin/audio-separator" ]] || die "audio-separator did not install an executable"

# ── rvc-fast (bundled engine) ───────────────────────────────────────────────
say "rvc-fast (bundled voice conversion engine)"
# Always reinstall from the checkout so updates to engine/rvc-fast are picked
# up; pip skips unchanged dependencies, so re-runs stay quick.
"${PIP[@]}" install --quiet "$ROOT/engine/rvc-fast[convert]"
[[ -x "$VENV/bin/rvc-fast" ]] || die "rvc-fast did not install an executable"
ok "installed $VENV/bin/rvc-fast"
"$VENV/bin/rvc-fast" info || warn "'rvc-fast info' failed; conversions may not work"

# ── Models ──────────────────────────────────────────────────────────────────
say "rvc-fast models (pitch + content, ~700 MB)"
cat <<'EOF'
    LICENSE NOTICE: VOKL and rvc-fast are MIT-licensed code, but the model
    weights downloaded next are not VOKL's and carry their own terms:
      - rmvpe.onnx (pitch): hosted by lj1995 under MIT plus a clause saying it
        is for research use only.
      - vec-768-layer-12.onnx (ContentVec): hosted in a repository tagged GPL-3.0.
      - Stem-separation weights (downloaded later by audio-separator) have no
        stated license.
    Check these terms before releasing audio commercially. Details:
    THIRD_PARTY_NOTICES.md.
EOF
if [[ "$SKIP_MODELS" == "1" ]]; then
	warn "skipped (--skip-models). VOKL will not convert until you run:"
	echo "      \"$VENV/bin/rvc-fast\" download all -o \"$MODELS\""
else
	"$VENV/bin/rvc-fast" download all -o "$MODELS"
fi

# ── Optional: rvc-cli ───────────────────────────────────────────────────────
if [[ "$WITH_RVC_CLI" == "1" ]]; then
	say "rvc-cli (optional PyTorch engine)"
	cat <<'EOF'
    LICENSE NOTICE: rvc-cli (https://github.com/blaisewf/rvc-cli) is licensed
    Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0).
    You may NOT use it, or audio you make with it, for commercial purposes.
    It is not part of VOKL and is downloaded from its own repository.
    It runs on the CPU only on Macs (no GPU acceleration), so it is slow.
    (rvc-fast's code has no such restriction; the model weights both engines
    use have their own terms, see THIRD_PARTY_NOTICES.md.)
EOF
	if [[ "$ASSUME_YES" != "1" ]]; then
		if [[ -t 0 ]]; then
			read -r -p "    Install rvc-cli under these terms? [y/N] " answer
			[[ "$answer" == [yY]* ]] || die "rvc-cli not installed (license not accepted)."
		else
			die "rvc-cli needs license confirmation; re-run interactively or add --yes."
		fi
	fi
	command -v git >/dev/null 2>&1 || die "git is required to download rvc-cli (xcode-select --install)."
	if [[ ! -d "$RVC_CLI_DIR/.git" ]]; then
		git clone --quiet "$RVC_CLI_REPO" "$RVC_CLI_DIR"
	fi
	git -C "$RVC_CLI_DIR" fetch --quiet origin
	git -C "$RVC_CLI_DIR" checkout --quiet "$RVC_CLI_COMMIT"
	ok "rvc-cli at ${RVC_CLI_COMMIT:0:7}"
	if [[ -x "$RVC_CLI_DIR/venv/bin/python" ]] && ! python_cli_ok "$RVC_CLI_DIR/venv/bin/python"; then
		warn "existing rvc-cli venv uses an unsupported Python; recreating it"
		rm -rf "$RVC_CLI_DIR/venv"
	fi
	if [[ ! -x "$RVC_CLI_DIR/venv/bin/python" ]]; then
		"$RVC_CLI_PYTHON" -m venv "$RVC_CLI_DIR/venv"
	fi
	"$RVC_CLI_DIR/venv/bin/python" -m pip --disable-pip-version-check install --quiet --upgrade pip wheel
	echo "    installing rvc-cli requirements (PyTorch, several GB; this takes a while)..."
	"$RVC_CLI_DIR/venv/bin/python" -m pip --disable-pip-version-check install -r "$RVC_CLI_DIR/requirements.txt"
	if [[ "$SKIP_MODELS" != "1" ]]; then
		echo "    downloading rvc-cli prerequisites (pitch/content models)..."
		(cd "$RVC_CLI_DIR" && venv/bin/python rvc_cli.py prerequisites --pretraineds_hifigan False --models True --exe False)
	fi
	ok "rvc-cli ready. Choose 'rvc-cli (PyTorch)' in VOKL > Settings to use it."
fi

# ── Done ────────────────────────────────────────────────────────────────────
say "Done"
cat <<EOF

VOKL's tools are installed in:
  $RUNTIME

Next steps
  1. Build and open the app:   ./scripts/bundle.sh && open dist/VOKL.app
EOF
if [[ "$VOKL_HOME" != "$HOME/Library/Application Support/VOKL" ]]; then
	cat <<EOF
     (You installed into a custom VOKL_HOME. Start VOKL with the same value, e.g.
      VOKL_HOME="$VOKL_HOME" dist/VOKL.app/Contents/MacOS/VOKL
      or set each tool's path in Settings.)
EOF
fi
cat <<EOF
  2. Bring your own voice model. VOKL's default engine needs an .onnx model.
     If you have an RVC .pth, convert it once:
       "$VENV/bin/rvc-fast" convert-model /path/to/your-voice.pth
     This writes your-voice.onnx next to it. Keep the .index file in the same folder.
  3. In VOKL, click "Choose a voice model (.pth or .onnx)" and pick the .onnx.

Only convert voices you own or have permission to use.
EOF
