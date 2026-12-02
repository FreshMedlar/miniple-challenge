#!/usr/bin/env bash
# Build (or just print) the vast.ai template for the rented RTX 3090 session.
# Settings and their sources: docs/VAST_3090.md.
#
# Dry run by default - it prints the `vastai create template` command and
# changes nothing. Pass --apply to actually create the template on your account.
#
#   bash scripts/vast_template.sh                       # print only
#   bash scripts/vast_template.sh --apply               # create it
#   bash scripts/vast_template.sh --apply \
#     --provisioning-url https://raw.githubusercontent.com/<you>/<fork>/<ref>/scripts/vast_provision.sh
#
# Without --provisioning-url the template contains no PROVISIONING_SCRIPT, so
# nothing is installed at boot: clone the repo yourself over SSH and run
# scripts/vast_provision.sh there. That path needs no public copy of this repo.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

name="miniple-3090-p0p4"
# Pinned for reproducibility: the -py312 variant supplies Python 3.12 on
# Ubuntu 24.04 with the CUDA 12.8 devel toolkit that scripts/install.sh wants.
image="vastai/base-image"
image_tag="cuda-12.8.1-cudnn-devel-ubuntu24.04-py312-2026-11-20"
disk_space="80"
provisioning_url=""
apply=0

# Offer filter, derived from the repo requirements (docs/VAST_3090.md section 2).
# Field names/operators: docs.vast.ai/cli/reference/search-offers.
search_params="gpu_name=RTX_3090 num_gpus=1 gpu_ram>=23 cpu_ram>=32 cpu_cores>=8"
search_params+=" disk_space>=60 cuda_vers>=12.8 inet_down>=100 duration>=2"
search_params+=" rentable=True rented=False reliability>=0.98 verified=True"

while (( $# )); do
  case "$1" in
    --apply) apply=1; shift ;;
    --name) name="$2"; shift 2 ;;
    --image-tag) image_tag="$2"; shift 2 ;;
    --disk) disk_space="$2"; shift 2 ;;
    --provisioning-url) provisioning_url="$2"; shift 2 ;;
    --search) search_params="$2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -n "$provisioning_url" ]]; then
  [[ "$provisioning_url" == https://* ]] \
    || { echo "provisioning URL must be https (it is fetched by the instance)" >&2; exit 2; }
  [[ "$provisioning_url" == *.sh ]] \
    || echo "warning: provisioning URL does not end in .sh - it must be a shell script" >&2
fi

desc="MiniPLE Track-A screening 3090 rig: RTX 3090 24GB, Python 3.12, torch 2.8.0/cu128,"
desc+=" FlashAttention 2.8.3.post1. Pinned environment for the P0-P4 probes in"
desc+=" docs/VAST_3090.md; exclusive GPU, on-demand, >=12h. Scratch training needs"
desc+=" no pretrained checkpoint."

cmd=(vastai create template
  --name "$name"
  --image "$image"
  --image_tag "$image_tag"
  --desc "$desc"
  --ssh --direct
  --disk_space "$disk_space"
  --search_params "$search_params")

if [[ -n "$provisioning_url" ]]; then
  cmd+=(--env "-p 1111:1111 -e PROVISIONING_SCRIPT=$provisioning_url")
else
  cmd+=(--env "-p 1111:1111")
fi

printf '# repo: %s\n' "$ROOT" >&2
printf '# image: %s:%s\n' "$image" "$image_tag" >&2
printf '# offers: %s\n' "$search_params" >&2
if [[ -z "$provisioning_url" ]]; then
  printf '# no PROVISIONING_SCRIPT: after SSH run\n' >&2
  printf '#   git clone --branch v1.1.0 https://github.com/spindro/miniple-challenge.git /workspace/miniple-challenge\n' >&2
  printf '#   bash /workspace/miniple-challenge/scripts/vast_provision.sh\n' >&2
fi
printf '+ ' >&2
printf '%q ' "${cmd[@]}" >&2
printf '\n' >&2

if (( ! apply )); then
  echo "dry run - nothing created; re-run with --apply" >&2
  exit 0
fi

command -v vastai >/dev/null 2>&1 \
  || { echo "vastai CLI not found (pip install vastai, then vastai set api-key ...)" >&2; exit 1; }
"${cmd[@]}"
