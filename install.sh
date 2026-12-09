#!/usr/bin/env sh
# easy-qwen4 bootstrap installer (Linux, NVIDIA RTX 50-series / sm_120).
#
#   curl -LsSf https://raw.githubusercontent.com/sorryhyun/easy-qwen4/main/install.sh | sh
#
# Installs uv and a Rust toolchain if missing, guides the CUDA 13.2 toolkit install if missing,
# clones this repo and the SGLang fork (sorryhyun/sglang, branch qwen4-local) into sglang-src/,
# and runs `uv sync` (builds sglang; takes a while). Weights come after: `make download`.
#
# Options (env vars, since args are awkward through a pipe):
#   QWEN4_DIR=./somewhere   target directory                  (default: ./easy-qwen4)
#   QWEN4_SKIP_CUDA=1       skip the CUDA 13.2 toolkit install/check
set -eu

REPO="https://github.com/sorryhyun/easy-qwen4.git"
SGLANG_REPO="https://github.com/sorryhyun/sglang.git"
SGLANG_BRANCH="qwen4-local"
DIR="${QWEN4_DIR:-${1:-easy-qwen4}}"

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = Linux ] || die "Linux only"
[ "$(uname -m)" = x86_64 ] || die "x86_64 only (the comfy-kitchen wheel)"
for c in curl git make cc; do
  command -v "$c" >/dev/null 2>&1 || die "$c is required (e.g. sudo apt install curl git build-essential)"
done

# 0. hardware: warn, don't stop ------------------------------------------------
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu=$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader 2>/dev/null | head -n1)
  say "GPU: $gpu"
  case "$gpu" in *", 12.0,"*) ;; *) warn "only tested on an RTX 5070 Ti (sm_120, 16 GB)";; esac
else
  warn "nvidia-smi not found; an NVIDIA driver >= 595 is required"
fi
mem_gb=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
[ "$mem_gb" -ge 60 ] || warn "${mem_gb} GB RAM: the experts and n-gram table take ~40 GB of pinned host memory; 64 GB is the tested size"

# 1. uv -------------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  say "installing uv (https://astral.sh/uv)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # shellcheck disable=SC1090
  [ -f "$HOME/.local/bin/env" ] && . "$HOME/.local/bin/env"
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || die "uv install failed; open a new shell and re-run"

# 2. Rust (sglang's extensions are built from source) ------------------------------
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
if ! command -v cargo >/dev/null 2>&1; then
  say "installing Rust (https://rustup.rs)"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  . "$HOME/.cargo/env"
fi
command -v cargo >/dev/null 2>&1 || die "Rust install failed; open a new shell and re-run"

# 3. CUDA 13.2 toolkit (sglang's build, Marlin / Triton JIT) ----------------------
# Reads the prompt from /dev/tty because stdin is the piped script (curl | sh).
cuda_ok() {
  for n in nvcc /usr/local/cuda-13.2/bin/nvcc /usr/local/cuda/bin/nvcc; do
    { command -v "$n" >/dev/null 2>&1 || [ -x "$n" ]; } || continue
    "$n" --version 2>/dev/null | grep -qE 'release 13\.2([^0-9]|$)' && return 0
  done
  return 1
}
if [ -n "${QWEN4_SKIP_CUDA:-}" ]; then
  say "QWEN4_SKIP_CUDA set: skipping the CUDA 13.2 toolkit check"
elif cuda_ok; then
  say "CUDA 13.2 toolkit detected"
elif [ ! -r /dev/tty ]; then
  say "CUDA 13.2 not found and no terminal is available to drive the installer."
  say "Install it, then re-run: https://developer.nvidia.com/cuda-13-2-0-download-archive"
  die "CUDA 13.2 toolkit required (QWEN4_SKIP_CUDA=1 to bypass)"
else
  say "CUDA 13.2 toolkit not found"
  RUN_URL="https://developer.download.nvidia.com/compute/cuda/13.2.0/local_installers/cuda_13.2.0_595.45.04_linux.run"
  cuda_run=$(mktemp)
  say "downloading the CUDA 13.2 installer (~4 GB) -> $cuda_run"
  curl -LsSf "$RUN_URL" -o "$cuda_run" || die "CUDA installer download failed"
  say "launching the CUDA installer with sudo: accept the EULA (deselect the Driver if yours is already >= 595)"
  sudo sh "$cuda_run" </dev/tty || say "installer exited non-zero; verifying anyway"
  printf 'Press Enter once CUDA has finished installing... '
  read -r _ </dev/tty
  rm -f "$cuda_run"
  cuda_ok || die "CUDA 13.2 still not detected; install from https://developer.nvidia.com/cuda-13-2-0-download-archive and re-run"
  say "CUDA 13.2 toolkit detected"
fi
for c in /usr/local/cuda-13.2 /usr/local/cuda; do
  [ -x "$c/bin/nvcc" ] && { export CUDA_HOME="$c"; export PATH="$c/bin:$PATH"; break; }
done

# 4. sources ----------------------------------------------------------------------
if [ -d "$DIR/.git" ]; then
  say "$DIR/ exists: updating"
  git -C "$DIR" pull --ff-only
else
  [ -e "$DIR" ] && [ -n "$(ls -A "$DIR" 2>/dev/null)" ] && die "$DIR/ exists and is not a qwen4 checkout; pass QWEN4_DIR"
  say "cloning $REPO -> $DIR/"
  git clone "$REPO" "$DIR"
fi
cd "$DIR"
if [ -d sglang-src/.git ]; then
  say "updating sglang-src ($SGLANG_BRANCH)"
  git -C sglang-src pull --ff-only
else
  say "cloning $SGLANG_REPO ($SGLANG_BRANCH) -> sglang-src/"
  git clone --filter=blob:none --single-branch -b "$SGLANG_BRANCH" "$SGLANG_REPO" sglang-src
fi

# 5. dependencies -------------------------------------------------------------------
say "running uv sync (torch cu132 + building sglang from source; may take a while)"
uv sync

cat <<EOF

$(printf '\033[1;32minstalled to %s/\033[0m' "$DIR")

Next steps:
  cd $DIR
  make download     # ~44 GB of weights into models/ (Hugging Face; no login needed)
  make launch       # server on :30000 + chat UI on http://127.0.0.1:30080
                    # the first start JIT-compiles Marlin (~5 min) and writes a 17 GiB expert cache
EOF
