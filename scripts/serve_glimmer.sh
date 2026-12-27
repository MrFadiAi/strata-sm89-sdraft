#!/bin/bash
# Stage-2 serve (2026-12-27). Usage: serve_glimmer.sh serial|sdraft|gate|serial-dump|sdraft-dump
#   serial      = serial mode, no dumps (gate-clean)
#   sdraft|gate = sampled drafting, no dumps, j.out on (gate-clean)
#   *-dump      = the 2026-12-26 diagnostic configs (dumps + NO_JOUT on sdraft)
MODE=$1
export LD_LIBRARY_PATH=$HOME/fixedlib
export GLIMMER_DRAFT_TEMP=0.35
case "$MODE" in
  serial)      export GLIMMER_NO_SAMPLED_DRAFT=1 ;;
  sdraft|gate) unset GLIMMER_NO_SAMPLED_DRAFT ;;
  serial-dump) export GLIMMER_NO_SAMPLED_DRAFT=1
               export GLIMMER_SDUMP=1
               rm -f /tmp/glimmer_serial_rows.bin ;;
  sdraft-dump) unset GLIMMER_NO_SAMPLED_DRAFT
               export GLIMMER_SDUMP=1 GLIMMER_SDUMP2=1 GLIMMER_SDUMP3=1 GLIMMER_NO_JOUT=1 GLIMMER_SDUMP6=1 GLIMMER_HEADDUMP=1
               rm -f /tmp/glimmer_sdraft_rows.bin /tmp/glimmer_sdraft_meta.bin /tmp/glimmer_pre.bin /tmp/glimmer_serial_rows.bin /tmp/glimmer_head_cands.bin ;;
  *) echo "usage: serve_glimmer.sh serial|sdraft|gate|serial-dump|sdraft-dump"; exit 1 ;;
esac
cd ~/strata_orig/engine/src/glimmer15 || exit 1
exec ~/strata_orig/venv/bin/python glimmer_serve.py serve \
  --model-dir /mnt/c/AI/_downloads/strata_pack \
  --gguf $HOME/models/gsq-rco-gguf/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
  --draft-gguf $HOME/models/gsq-rco-gguf/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --runner build89/glimmer_runner \
  --capacity 16384 --kv-type int8 --port 8090
