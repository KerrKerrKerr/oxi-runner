#!/usr/bin/env bash
# Download the Terrain Diffusion 30 m weight bundle for oxi-runner.
# Tries Hugging Face first and optionally falls back to the GitHub Git LFS `weights` branch.
set -euo pipefail

HF_REPO=${OXI_HF_REPO:-BurntSynapse/oxi-terrain-diffusion}
GIT_URL=${OXI_WEIGHTS_GIT_URL:-https://github.com/KerrKerrKerr/oxi-runner.git}
GIT_BRANCH=${OXI_WEIGHTS_BRANCH:-weights}

DEST="./weights"
SOURCE="auto"
DEST_SET=0

usage() {
    cat <<EOF
Usage: bash tools/fetch_weights.sh [DEST_DIR] [--source auto|hf|gh-lfs]

Options:
  DEST_DIR              Destination directory (default: ./weights)
  --source MODE         Where to download weights from (default: auto)
                          auto    Try Hugging Face first, fall back to GitHub LFS
                          hf      Hugging Face only ($HF_REPO)
                          gh-lfs  GitHub Git LFS \`$GIT_BRANCH\` branch only ($GIT_URL)
  -h, --help            Show this help

Environment overrides:
  OXI_HF_REPO           Hugging Face repo ID (default: $HF_REPO)
  OXI_WEIGHTS_GIT_URL   Git URL for Git LFS fallback (e.g. git@github.com:KerrKerrKerr/oxi-runner.git)
  OXI_WEIGHTS_BRANCH    Git branch for Git LFS fallback (default: $GIT_BRANCH)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --source)
            [[ $# -ge 2 ]] || { echo "Missing value for --source" >&2; exit 2; }
            SOURCE=$2
            shift 2
            ;;
        --source=*)
            SOURCE=${1#*=}
            shift
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [[ $DEST_SET -eq 0 ]]; then
                DEST=$1
                DEST_SET=1
                shift
            else
                echo "Unexpected argument: $1" >&2
                usage >&2
                exit 2
            fi
            ;;
    esac
done

case "$SOURCE" in
    auto|hf|gh-lfs) ;;
    *)
        echo "Invalid --source '$SOURCE' (expected auto, hf, or gh-lfs)" >&2
        exit 2
        ;;
esac

verify_bundle() {
    local dir=$1
    [[ -f "$dir/SHA256SUMS" ]] || return 1
    (cd "$dir" && sha256sum -c SHA256SUMS)
}

fetch_hf() {
    local dir=$1
    mkdir -p "$dir/coarse_model"
    if command -v hf >/dev/null 2>&1; then
        echo "Downloading weights from Hugging Face ($HF_REPO) via hf CLI..."
        hf download "$HF_REPO" --local-dir "$dir"
        return $?
    fi
    if ! command -v curl >/dev/null 2>&1; then
        echo "Neither 'hf' nor 'curl' is available for Hugging Face download." >&2
        return 1
    fi
    echo "Downloading weights from Hugging Face ($HF_REPO) via curl..."
    local base="https://huggingface.co/${HF_REPO}/resolve/main"
    local rel
    for rel in \
        LICENSE \
        SHA256SUMS \
        coarse_model/config.json \
        proposed.safetensors \
        96L2.safetensors \
        64L2.safetensors \
        coarse_model/diffusion_pytorch_model.safetensors
    do
        local dst="$dir/$rel"
        mkdir -p "$(dirname "$dst")"
        curl -fL --retry 2 --connect-timeout 15 -o "${dst}.part" "${base}/${rel}"
        mv -f "${dst}.part" "$dst"
    done
}

fetch_gh_lfs() {
    local dir=$1
    if ! command -v git >/dev/null 2>&1; then
        echo "'git' is required for GitHub LFS fallback." >&2
        return 1
    fi
    if ! git lfs version >/dev/null 2>&1; then
        echo "'git-lfs' is required for GitHub LFS fallback (install git-lfs and run 'git lfs install')." >&2
        return 1
    fi
    echo "Downloading weights from GitHub LFS ($GIT_URL @ $GIT_BRANCH)..."
    if [[ -d "$dir/.git" ]]; then
        git -C "$dir" fetch --depth 1 origin "$GIT_BRANCH"
        git -C "$dir" checkout -B "$GIT_BRANCH" FETCH_HEAD
        git -C "$dir" lfs pull
        return 0
    fi
    if [[ -e "$dir" && -n "$(ls -A "$dir" 2>/dev/null || true)" ]]; then
        local tmp
        tmp=$(mktemp -d "${dir}.lfs.XXXXXX")
        trap 'rm -rf "$tmp"' RETURN
        git clone --branch "$GIT_BRANCH" --single-branch --depth 1 "$GIT_URL" "$tmp"
        git -C "$tmp" lfs pull
        mkdir -p "$dir/coarse_model"
        cp -f "$tmp/LICENSE" "$tmp/SHA256SUMS" "$tmp/proposed.safetensors" \
              "$tmp/96L2.safetensors" "$tmp/64L2.safetensors" "$dir/"
        cp -f "$tmp/coarse_model/config.json" \
              "$tmp/coarse_model/diffusion_pytorch_model.safetensors" "$dir/coarse_model/"
    else
        rm -rf "$dir"
        git clone --branch "$GIT_BRANCH" --single-branch --depth 1 "$GIT_URL" "$dir"
        git -C "$dir" lfs pull
    fi
}

if [[ "$SOURCE" == "hf" ]]; then
    fetch_hf "$DEST"
    verify_bundle "$DEST"
elif [[ "$SOURCE" == "gh-lfs" ]]; then
    fetch_gh_lfs "$DEST"
    verify_bundle "$DEST"
else
    if fetch_hf "$DEST" && verify_bundle "$DEST"; then
        echo "Weights verified in $DEST (source: Hugging Face)."
        exit 0
    fi
    echo "Hugging Face download unavailable; falling back to GitHub LFS..." >&2
    fetch_gh_lfs "$DEST"
    verify_bundle "$DEST"
fi

echo "Weights verified in $DEST."
