# maya-ik2-park

**Inkling 2 Mini at 262K context on two RTX 3060s, with conversations that park instead of being re-read.**

A fork of [Project Maya](https://github.com/mw00/project-maya) (MIT) by Peasant Smith and the Project Maya
contributors, taken at commit [`8c9914df`](https://github.com/mw00/project-maya/commit/8c9914df5f9755f255a697e5f520205f5fc50fdc)
(2026-11-27). It adds three commits to one of Maya's engines, `maya-ik2`, for one setup:

- **the model**: Inkling-2-Mini, Unsloth's `UD-Q4_K_XL` GGUF, with a DSpark drafter;
- **the hardware**: two 12 GB RTX 3060s with no P2P link, GPU clock capped at 1500 MHz;
- **the workload**: a coding agent and its subagents taking turns on a single engine slot.

Everything else is Project Maya as it was on that date. Its README is kept as [README.maya.md](README.maya.md).

> This engine is one piece of [overcommit](https://github.com/Andre-Sacilotti/overcommit), which has the scheduler,
> the exact engine config and the scripts that download and convert the model.

## Why

With one slot, an agent and its subagent evict each other: every switch re-reads the whole prompt. On this machine
that costs 36 to 180 seconds at long contexts. Parking keeps the idle conversations in pinned RAM, or on the SSD when
RAM runs out, and copies them back.

| switching between a 112K and a 110K conversation | time |
|---|---:|
| reading the prompt again | ~180 s |
| back from pinned RAM | **~3.4 s** |
| back from the SSD | **~6 s** |

Answers were identical to a run without the switch. Measured 2026-11-28 with an f16 KV cache (~36 KiB per position).
The current profile uses fp8, which halves that.

## What was changed

### 1. Two-GPU decode without P2P

All switches are opt-in. The first group leaves greedy output unchanged.

| switch | what it does |
|---|---|
| `IK2_HEAD_SPLIT=f` | runs the output head's last rows on GPU 1 and merges the candidates on GPU 0 |
| `IK2_TWO_DYN`, `IK2_TWO_DYN_OFF`, `IK2_TIER_W`, `IK2_TWO_BAL` | balance the expert split between the cards |
| `IK2_ONE_POLLER`, `IK2_X_FUSE` | cheaper hand-offs between the cards |
| `IK2_DRAFT_Q4=1` | runs the drafter's Q8_0 matrices in 4 bits, 1.72 → 1.37 ms a step. Only the drafts change, not the answers |

Eight code prompts, short context, f16 KV at 120K:

| | before | after |
|---|---:|---:|
| greedy | 125.4 tok/s | **132.8 tok/s** |
| temperature 1 | 112.8 tok/s | **119.4 tok/s** |

These are the best case. The current 262K fp8 profile measured 89.6 tok/s at temperature 1 on 2026-12-06, and about
65 tok/s was measured near 100K tokens of context with the earlier f16 profile.

### 2. Conversation parking (`IK2_PARK`)

| switch | default | meaning |
|---|---:|---|
| `IK2_PARK=1` | off | keep idle conversations in pinned RAM |
| `IK2_PARK_N` | 2 | how many conversations to keep |
| `IK2_PARK_GB` | 8 | pinned RAM limit |
| `IK2_PARK_FREE_GB` | 5 | system RAM that must stay available |
| `IK2_PARK_MIN` | 4096 | shortest conversation worth parking, in tokens |
| `IK2_PARK_DISK=DIR` | off | overflow to files in `DIR`, written with `O_DIRECT` and unlinked at once |
| `IK2_PARK_KEEP=1` | off | with `IK2_PARK_DISK`, keep the conversations across engine restarts |

The server reads two optional request headers, `x-opencode-session-id` and `x-opencode-parent-session-id`. With them
the engine drops a conversation its session abandoned (after a compaction, for example) instead of copying it, keeps
subagents in RAM only, and gives subagents up first. `GET /park` reports what is parked.

### 3. Pageable staging

The fixed block of each parked conversation and the staging buffer moved from pinned to pageable memory, so a
conversation can still go to the SSD when RAM is low.

### Tools

| tool | purpose |
|---|---|
| `tools/ik2_nvfp4_overlay.py` | re-encodes the Q8_0 experts of chosen layers as NVFP4, read over the model with `IK2_OVERLAY`. Lossy |
| `tools/ik2_draft_vocab.py` | builds a smaller vocabulary for the drafter |
| `tools/ik2_kl.py` | KL, top-1 agreement and next-token accuracy between two runs |
| `tools/ik2_bench_local.sh` | one command-line benchmark run |

## Build

Linux, CUDA 12.x, CMake, Ninja and two sm_86 GPUs. This is the build used in production, with CUDA 12.2:

```sh
cmake -S . -B build-park -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
      -DMAYA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86
ninja -C build-park maya-ik2
```

## Run

The easiest route is [overcommit](https://github.com/Andre-Sacilotti/overcommit): it pins every download, builds the
tokenizer and the NVFP4 overlay, and has the full JSON config. By hand, the part that matters is the environment:

```json
"env": {
  "IK2_KV": "fp8",
  "IK2_HEAD_SPLIT": "0.49", "IK2_DRAFT_Q4": "1", "IK2_X_FUSE": "1", "IK2_ONE_POLLER": "1",
  "IK2_TWO_DYN": "1", "IK2_TWO_DYN_OFF": "1", "IK2_TWO_BAL": "0.15", "IK2_TIER_W": "6-17:0.25",
  "IK2_PARK": "1", "IK2_PARK_N": "4", "IK2_PARK_DISK": "/path/on/your/ssd"
}
```

```sh
python serve/server.py --engine maya --config your-config.json --host 127.0.0.1 --port 18111
```

The server speaks the OpenAI and Anthropic APIs.

## Limitations

- Parking needs a single slot: it is off with `--parallel`, KV streaming or tensor parallel.
- Parked conversations are plain, unencrypted token state. Without `IK2_PARK_KEEP` they are gone when the engine stops.
- The split settings were tuned on 2× RTX 3060 at 1500 MHz. Other cards need their own.
- Only Linux with CUDA was tested.

## Branch layout

`main` is the upstream commit, the three engine commits, and a last commit that only touches the docs and removes
upstream's CI workflows. See the engine changes with:

```sh
git log 188f7e75d0a2..main
```

This repo uses SHA-256 object ids, so its commit hashes differ from upstream's. The history is the same, but Git cannot
fetch or merge between it and the SHA-1 upstream.

## Credits and license

The engine, the server and nearly all of the code are by Peasant Smith and the
[Project Maya](https://github.com/mw00/project-maya) contributors, who build on
[Strata](https://github.com/Niko1221/Strata). MIT, see [LICENSE](LICENSE). Model files keep their own licenses.
