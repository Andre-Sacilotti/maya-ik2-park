#!/usr/bin/env bash
# One run of maya-ik2's CLI on this PC's layout (Inkling-2-Mini UD-Q4_K_XL, greedy), its log in $IK2_OUT/TAG.log and
# the lines that matter printed.  Local measurements only: it needs the GPUs free (no engine loaded).
#
#   tools/ik2_bench_local.sh TAG IDS_FILE [more maya-ik2 arguments]
#
# IDS_FILE: one line of comma-separated token ids (a request in the model's chat template).
# Its own switches: IK2_BIN (build/maya-ik2), IK2_OUT (/dev/shm/ik2bench/out), IK2_CTX (200000), IK2_GPUS (2),
# IK2_DRAFTING (on | off), IK2_GEN (512), IK2_SMI=1 (GPU use and PCIe link sampled twice a second into TAG.smi).
# Every other IK2_* variable of the caller reaches the engine (IK2_DEPTH, IK2_SPEC_PROF, IK2_DRAFT_WIDTH, ...).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 2 ] || { sed -n '2,10p' "$0"; exit 2; }
tag=$1 ids=$2
shift 2
bin=${IK2_BIN:-$ROOT/build/maya-ik2}
out=${IK2_OUT:-/dev/shm/ik2bench/out}
M=$ROOT/models/Inkling-2-Mini
drafting=${IK2_DRAFTING:-on}
mkdir -p "$out"
export LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:/usr/local/cuda-12.2/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export IK2_KV=${IK2_KV:-fp8} IK2_WARM=${IK2_WARM:-$ROOT/data/expert-profile-ik2mini.bin}
args=(--model "$M/Inkling-2-Mini-UD-Q4_K_XL.gguf" --max-context "${IK2_CTX:-200000}" --gpus "${IK2_GPUS:-2}"
      --drafting "$drafting" --tokens "@$ids" --gen "${IK2_GEN:-512}")
[ "$drafting" = off ] || args+=(--draft "$M/dspark-Inkling-2-Mini-Q8_0.gguf")
log=$out/$tag.log
{
    echo "# $(date -Is) $tag  $(env | grep '^IK2_' | sort | tr '\n' ' ')"
    echo "# $bin ${args[*]} $*"
} > "$log"
smi_pid=
if [ "${IK2_SMI:-0}" = 1 ]; then
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,pcie.link.gen.current --format=csv,noheader,nounits \
        -lms 500 > "$out/$tag.smi" 2>/dev/null &
    smi_pid=$!
fi
cd "$ROOT"
rc=0
"$bin" "${args[@]}" "$@" >> "$log" 2>&1 || rc=$?
[ -z "$smi_pid" ] || kill "$smi_pid" 2>/dev/null || true
[ $rc -eq 0 ] || echo "EXIT $rc" >> "$log"
echo "== $tag"
grep -E "^(experts |drafting:|two GPUs|INFO hand|offload:|prompt:|speculative:|steps:|the drafter's step|two prof|kv lending|generation:|forced:|NOTE|EXIT)" \
    "$log" | cut -c1-420 || true
if [ -s "$out/$tag.smi" ]; then
    awk -F', *' '$2 > 5 { n[$1]++; u[$1] += $2; if ($3 > m[$1]) m[$1] = $3; g[$1] = $4 }
         END { for (i in n) printf "gpu %s: %.0f%% busy on average over %d samples, %d MiB at most, PCIe gen %s\n", i, u[i] / n[i], n[i], m[i], g[i] }' \
        "$out/$tag.smi" | sort
fi
