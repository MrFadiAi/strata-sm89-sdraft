# Muse-Glimmer on native Windows via Tundra — 85 tok/s on an RTX 4080

**Status: working, verified 2026-12-28.** This guide builds [alesha-pro/Tundra](https://github.com/alesha-pro/Tundra)
(v0.2.0-dev `main` + the four open Realmagnum Ada PRs) **natively for RTX 40-series (sm_89)** on Windows and serves
Muse-Glimmer-1.5-30B with full correctness at **78.6–85.1 tok/s** end-to-end — no WSL, no compatibility shim.

## Why the released Windows build fails on RTX 40-series

The v0.1.0 Windows ZIP ships sm_86 (RTX 30-series) cubins. On sm_89 cards they load via minor-revision compatibility
and **produce garbage** — corrupted text serial, instant all-zero tokens with the drafter (~20 configurations tried,
every documented `GLIMMER_*` knob included). The same code compiled as **native `89-real` SASS is correct**, which
points at the sm_86-cubins-on-sm_89 path itself as the poisoned piece (see the upstream thread:
[issue #15](https://github.com/alesha-pro/Tundra/issues/15) and its resolution comment).

## Receipts (RTX 4080 16 GB, AD103, driver 610.88, Windows 11 Pro, Muse IQ3_XXS + DFlash Q4_K drafter)

| Check | Result |
|---|---|
| Raw greedy "What is 37 × 19?" | answers **703**, stops cleanly at `<|eot|>` |
| 3 × 1,200-token chat generations (prose / technical / structured) | coherent, correct, well-structured; **78.6 / 83.0 / 85.1 tok/s** end-to-end incl. reasoning |
| Needle retrieval, ~10K-token prompt | exact hit ("ZX-88-NOVA"); prefill **1,549–1,644 tok/s** |
| Context / vision | 262,144 ctx at verification; **default now 524,288 (512K)** per the context-scaling bench, images on |
| Context scaling 128K / 512K / 1M | full bench in [CONTEXT-SCALING.md](CONTEXT-SCALING.md): 70 s / 10.4 min / 11 h 13 m TTFT; 164 / 84 / 2.7 tok/s decode; recall exact at 512K and 1M |
| For comparison | our WSL Strata fork + sdraft: 44 tok/s · llama.cpp b13751 serial: 40 tok/s |

## Toolchain

- Windows 10/11 x64, NVIDIA driver, ~40 GB free on C:
- **MSVC 19.44** — VS Build Tools 2022 with the "Desktop development with C++" workload
  (`vs_BuildTools.exe --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended`)
- **CUDA toolkit 12.8** (12.8.93 used here)
- `pip install cmake==3.31.10 ninja` (exact cmake version per upstream BUILDING.md)

## Build

```bat
git clone https://github.com/alesha-pro/Tundra C:\AI\src\tundra
cd C:\AI\src\tundra
git fetch origin pull/5/head:pr5 pull/6/head:pr6 pull/7/head:pr7 pull/8/head:pr8
git checkout -b win89 main
git merge --no-edit pr5 pr6 pr7 pr8        :: Realmagnum's Ada fixes (#5 #6 #7 #8)
```

Then configure + build (`build_win89.cmd`):

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd /d C:\AI\src\tundra\engine
cmake --preset ada-89 -DSTRATA_BUILD_GLIMMER=ON -DTUNDRA_MODULAR=OFF
cmake --build --preset ada-89 --target strata-glimmer -j 30
```

Notes that cost us time — don't skip:

- **`-DTUNDRA_MODULAR=OFF` is required on MSVC 19.44 + nvcc 12.8.93**: the v2 modular subsystems hit ~100 CCCL
  header errors in `src/modular/parallel/ep_dispatch.cu` (`inline` nonstatic data member in libcu++). Core and
  `strata-glimmer` build cleanly without them. (Reported upstream.)
- **`strata-glimmer` is not in the default `all` target** — pass `--target strata-glimmer` (and `-DSTRATA_BUILD_GLIMMER=ON`
  at configure time). Realmagnum's #8 adds the `ada-89` preset on the main runner side.
- Output lands at `engine\build\ada-89\strata-glimmer.exe`; copy it to the repo root as `tundra-glimmer.exe` for the
  orchestrator.

## Stage the model + serve

```bat
mkdir models\glimmer\gsq-rco-gguf
mklink /H models\glimmer\gsq-rco-gguf\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf C:\AI\_downloads\strata_pack\gsq-rco-gguf\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
mklink /H models\glimmer\gsq-rco-gguf\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf C:\AI\_downloads\strata_pack\gsq-rco-gguf\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
mklink /J models\glimmer\packed-int4 C:\AI\_downloads\strata_pack\packed-int4
python configs\prepare.py glimmer
python terminal\strata.py serve --config glimmer.json     :: http://127.0.0.1:8080/v1
```

(Weights come from `hf download alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata` — see the README's model section;
hardlinks keep a single copy on disk.)

## Verify

```bat
engine\build\ada-89\strata-glimmer.exe --info models\glimmer\gsq-rco-gguf\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
```

then a raw greedy check (`--ids` with pre-tokenized ids) — the model should answer `703` for "What is 37 times 19?"
and stop at `<|eot|>`.

## Safety hatch

`set GLIMMER_DISABLE_SOLO_GRAPHS=1` disables all CUDA-graph capture/replay in the glimmer runner (every call site
has an eager fallback). On the native build graphs behaved identically for us, but if a driver/GPU combination ever
misbehaves again, this switch isolates it instantly — upstreamed as
[PR #19](https://github.com/alesha-pro/Tundra/pull/19).

## Where this fits

This repo's main line is the **sdraft fork** (exact-sampled drafting on the Strata base, WSL/Linux). The Tundra
native-Windows path above is the no-WSL alternative: it trades sdraft's exactness receipts for the upstream engine's
native-Ada kernels and ~85 tok/s serving. Both run the same model files.
