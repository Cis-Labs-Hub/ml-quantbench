#!/bin/bash
# ML-QuantBench follow-up control chain (README.md, Controls). One GPU machine, run from this directory after
# run_audit.sh, with run 1's results in $R. Resumable like run_audit.sh: every unit writes its own files and is skipped when they exist;
# a unit whose configuration check fails has its outputs renamed *.invalid.parquet (kept for inspection, never
# analysed) and is listed at the end. Stages, most valuable first:
#   kv    V5: own-sample KL of RadixArk-Qwen, unsloth-Qwen and nvidia-Gemma NVFP4 with a BF16 KV cache (<v>@kvbf16)
#   bos   V1: reference-text scoring of all 8 Gemma runs on BOS-corrected documents (score_refbos.parquet)
#   refchat  follow-up 2: diagnostic of Gemma BF16 on 60 documents in 6 formats (diag_gemma_ref.py), then the
#         first pre-registered chat-wrapped format that passes refchat.RULE on all 1,800 documents scores all
#         8 Gemma runs (score_refchat.parquet; REFCHAT_QWEN=1 adds the 9 Qwen runs); none passes: not measurable
#   v6    V6: RedHat Gemma NVFP4 through Marlin W4A16 (@w4a16), and dequantized offline to BF16 (-dq, -dqfused)
#   report  per-variant tables + pooled statistics into $R/report_${REPORT_TAG}_<base>[_gguf]; tarball of new files
#
#   nohup bash run_followup.sh >> qb_followup.log 2>&1 &
#   STAGES="kv bos" SKIP_DEQUANT=1 bash run_followup.sh ...      # subsets; SKIP_W4A16=1 likewise
# Markers: "=== [time] stage", CHECK_OK / CHECK_FAIL, SOFT_FAIL (non-fatal), STAGE_FAILED (fatal), ALL_DONE,
# TEARDOWN_CRASH (non-zero exit after every stage printed its done marker and wrote its output: completed),
# REFCHAT_REJECTED / REFCHAT_NOT_MEASURABLE. Never overwrite this file while a chain is running: bash reads
# scripts lazily, so the running chain would execute the new text from its current byte offset.
QB=${QB:-$(cd "$(dirname "$(readlink -f "$0")")" && pwd)}
ROOT=${ROOT:-$QB}
VENV=${VENV:-$QB/.venv}               # vLLM 0.34.0 with compressed-tensors 0.17.0 (setup_vm.sh)
R=${R:-$QB/results_raw}
W=${W:-$QB/work}
DQ=${DQ:-$QB/dq}
L=${L:-$QB/logs_followup}
TGZ=${TGZ:-$QB/qb_followup.tgz}
MAINLOG=${MAINLOG:-$QB/qb_followup.log}
STAGES=${STAGES:-"kv bos refchat v6 report"}
REFCHAT_QWEN=${REFCHAT_QWEN:-0}        # 1: also score the 9 Qwen runs in the confirmed wrapped format (off by default: Qwen's raw reference text passes refchat.RULE)
REPORT_TAG=${REPORT_TAG:-followup}     # report directories: $R/report_${REPORT_TAG}_<base>...
VTIMEOUT=${VTIMEOUT:-2700}
SKIP_DEQUANT=${SKIP_DEQUANT:-0}
SKIP_W4A16=${SKIP_W4A16:-0}

stamp(){ echo "=== [$(date '+%F %T')] $*"; }
cd "$QB" || { echo "STAGE_FAILED no $QB"; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate" || { echo "STAGE_FAILED venv $VENV"; exit 1; }
export HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$L"
[ -f "$L/.start" ] || touch "$L/.start"           # files newer than this go into the tarball
stamp "start followup stages=[$STAGES] SKIP_DEQUANT=$SKIP_DEQUANT SKIP_W4A16=$SKIP_W4A16 REFCHAT_QWEN=$REFCHAT_QWEN"
FAILED=""
soft(){ echo "SOFT_FAIL $*"; FAILED="$FAILED $1"; }
has(){ echo " $STAGES " | grep -q " $1 "; }

# ------------------------------------------------------------------------------------------------------ helpers
vinfo(){ python - "$1" "$2" <<'EOF'
import json, sys
import variants as VS
name, key = sys.argv[1], sys.argv[2]
if key in ("base_model", "base_rev"):
    b = VS.BASES[name]; print(b["model"] if key == "base_model" else b["revision"]); sys.exit()
i = VS.info(name)
if key == "vllm_kwargs":
    print(json.dumps(i["vllm_kwargs"]))
elif key == "derived":
    print(1 if i["checkpoint"] in VS.DERIVED else 0)
else:
    print(i.get(key, "") or "")
EOF
}

download(){ # repo rev [pattern]
  python - "$1" "$2" "${3:-}" <<'EOF'
import sys, time
from huggingface_hub import snapshot_download
repo, rev, pat = sys.argv[1], sys.argv[2], sys.argv[3]
t = time.time()
allow = [pat] if pat else ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "tokenizer*"]
p = snapshot_download(repo, revision=rev, allow_patterns=allow)
print(f"[dl] {repo}@{rev[:7]} {pat} {time.time()-t:.0f}s -> {p}", flush=True)
EOF
}

snapshot(){ python -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], revision=sys.argv[2], local_files_only=True))" "$1" "$2"; }

purge(){ # repo: drop its weights from the HF cache
  python - "$1" <<'EOF'
import sys
from huggingface_hub import scan_cache_dir
c = scan_cache_dir()
h = [r.commit_hash for repo in c.repos if repo.repo_id == sys.argv[1] for r in repo.revisions]
if h:
    s = c.delete_revisions(*h); print(f"[purge] {sys.argv[1]} frees {s.expected_freed_size_str}"); s.execute()
EOF
}

prefetch(){ # name: background download of a hub checkpoint (no-op for derived ones)
  [ -z "$1" ] && return
  [ "$(vinfo "$1" derived)" = 1 ] && return
  download "$(vinfo "$1" repo)" "$(vinfo "$1" revision)" "$(vinfo "$1" file)" > /dev/null 2>&1 &
}

outs_done(){ # dir stages: all stage outputs exist
  local d=$1 s
  for s in ${2//,/ }; do [ -f "$d/$s.parquet" ] || return 1; done
}

invalidate(){ # dir stages reason
  local s
  for s in ${2//,/ }; do [ -f "$1/$s.parquet" ] && mv "$1/$s.parquet" "$1/$s.invalid.parquet"; done
  echo "$3" > "$1/INVALID.txt"
}

done_markers(){ # log variant runtime stage...: every stage this process ran printed its completion marker
  local log=$1 v=$2 rt=$3 s; shift 3
  if [ "$rt" = vllm ]; then
    for s in "$@"; do grep -qF "[qb] $v $s done" "$log" || return 1; done
  else
    grep -qF "[gguf] $v done" "$log" || return 1
  fi
}

# unit V STAGES SETS CHECK NEXT: one vLLM or llama.cpp process for variant V
unit(){
  local V=$1 ST=$2 SETS=$3 CHECK=$4 NEXT=$5
  local OUT="$R/$V" LOG="$L/$V.${ST//,/+}.log" B RT BM BR REPO REV FILE MODEL rc MISS="" s
  if outs_done "$OUT" "$ST"; then echo "[skip] $V $ST done"; return 0; fi
  for s in ${ST//,/ }; do [ -f "$OUT/$s.parquet" ] || MISS="$MISS $s"; done
  B=$(vinfo "$V" base); RT=$(vinfo "$V" runtime); BM=$(vinfo "$B" base_model); BR=$(vinfo "$B" base_rev)
  stamp "unit $V stages=$ST sets=$SETS ($RT)"
  if [ "$(vinfo "$V" derived)" = 1 ]; then
    MODEL="$DQ/$(vinfo "$V" checkpoint)"; REV=""
    [ -f "$MODEL/model.safetensors.index.json" ] || { soft "$V" "no dequantized model at $MODEL"; return 1; }
  else
    REPO=$(vinfo "$V" repo); REV=$(vinfo "$V" revision); FILE=$(vinfo "$V" file); MODEL=$REPO
    download "$REPO" "$REV" "$FILE" || { soft "$V" "download"; return 1; }
  fi
  prefetch "$NEXT"
  if [ "$RT" = vllm ]; then
    timeout "$VTIMEOUT" python qb_vllm.py --model "$MODEL" ${REV:+--revision "$REV"} --tokenizer "$BM" \
      --tokenizer-revision "$BR" --name "$V" --work "$W/$B" --out "$OUT" --stages "$ST" --sets "$SETS" \
      --extra "$(vinfo "$V" vllm_kwargs)" 2>&1 | tee "$LOG"
    rc=${PIPESTATUS[0]}
  else
    timeout "$VTIMEOUT" python qb_gguf.py --repo "$REPO" --revision "$REV" --file "$FILE" --name "$V" --tokenizer "$BM" \
      --work "$W/$B" --out "$OUT" --stages "$ST" --sets "$SETS" 2>&1 | tee "$LOG"
    rc=${PIPESTATUS[0]}
  fi
  pkill -9 -f "EngineCore" 2>/dev/null; pkill -9 -f "llama-server" 2>/dev/null; sleep 5
  if [ "$rc" -ne 0 ]; then
    # vLLM 0.34.0 can abort at interpreter shutdown (rc 134: "PyEval_SaveThread ... finalizing", nanobind leak
    # report) after all work is written; outputs are written atomically (tmp + rename), so present = complete
    # shellcheck disable=SC2086
    if outs_done "$OUT" "$ST" && done_markers "$LOG" "$V" "$RT" $MISS; then
      echo "TEARDOWN_CRASH $V rc=$rc after the done marker of [${MISS# }]; outputs complete: treated as completed (log $LOG)"
    else
      soft "$V" "rc=$rc (log $LOG)"; return 1
    fi
  fi
  if [ -n "$CHECK" ] && ! python followup_checks.py log --log "$LOG" --kind "$CHECK"; then
    invalidate "$OUT" "$ST" "configuration check '$CHECK' failed, see $LOG"; soft "$V" "config check $CHECK"; return 1
  fi
  return 0
}

# per base: SFX_<base> = "" (run-1 samples intact or reproduced exactly) or "@regen" (no associative arrays: bash 3 ok)
set_sfx(){ printf -v "SFX_$1" '%s' "$2"; }
get_sfx(){ local n="SFX_$1"; echo "${!n}"; }
ensure_work(){ # base: run-1 work files and samples present (regenerated deterministically otherwise)
  local B=$1 BM BR rc
  BM=$(vinfo "$B" base_model); BR=$(vinfo "$B" base_rev)
  set_sfx "$B" ""
  if [ ! -f "$W/$B/chat.jsonl" ]; then
    echo "[work] $W/$B/chat.jsonl missing: re-running prepare.py (deterministic for the same tokenizer revision)"
    python prepare.py --base "$BM" --revision "$BR" --data data --out "$W/$B" || { echo "STAGE_FAILED prepare $B"; return 1; }
  fi
  python followup_checks.py samples --work "$W/$B" --ref-score "$R/$B-bf16/score.parquet"; rc=$?
  [ $rc -eq 0 ] && return 0
  [ $rc -eq 2 ] && mv "$W/$B/samples.jsonl" "$W/$B/samples.run1-mismatch.jsonl"
  echo "[work] $B: run-1 BF16 samples unavailable; regenerating with the same seeds"
  unit "$B-bf16@regen" "sample,score" own "" "" || { echo "STAGE_FAILED regen $B"; return 1; }
  python followup_checks.py regen --ref-score "$R/$B-bf16/score.parquet" --new-score "$R/$B-bf16@regen/score.parquet" \
    --out "$W/$B/regen_verify.json" && return 0
  set_sfx "$B" "@regen"
  echo "[work] $B: regenerated samples differ from run 1 (see $W/$B/regen_verify.json): baselines are rescored as @regen"
}

# ------------------------------------------------------------------------------------------------- preflight
stamp preflight
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$busy" -gt 0 ] && echo "[warn] $busy GPU processes already running"
python -c "import vllm, torch, compressed_tensors as ct, transformers as t; print('vllm', vllm.__version__, 'torch', torch.__version__, 'compressed-tensors', ct.__version__, 'transformers', t.__version__)" \
  || { echo "STAGE_FAILED venv imports"; exit 1; }
python -c "import vllm, sys; sys.exit(vllm.__version__ != '0.34.0')" || echo "[warn] vLLM is not 0.34.0: the KV/Marlin/fused-scale code paths were read from v0.34.0"
[ -x "${LLAMA_DIR:-$QB/llama.cpp}/score" ] || echo "[warn] ${LLAMA_DIR:-$QB/llama.cpp}/score missing: GGUF units will fail (gguf/build.sh)"
df -h "$ROOT" | tail -1
for f in data/ref_text.jsonl data/chat_prompts.jsonl "$R/qwen38-bf16/score.parquet" "$R/gemma4-bf16/score.parquet"; do
  [ -f "$f" ] || { echo "STAGE_FAILED missing $f"; exit 1; }
done

# ---------------------------------------------------------------------------------------- stage kv (V5, cheapest)
KV="qwen38-radixark-nvfp4 qwen38-unsloth-nvfp4 gemma4-nvidia-nvfp4"
if has kv; then
  stamp "stage kv"
  for B in qwen38 gemma4; do ensure_work "$B" || soft "work-$B" "samples"; done
  LIST=""
  for X in $KV; do
    B=${X%%-*}
    LIST="$LIST $X@kvbf16"
    if [ "$(get_sfx "$B")" = "@regen" ]; then
      LIST="$LIST $X@regen"
      [ "$B" = qwen38 ] && LIST="$LIST qwen38-nvidia-nvfp4@regen"
    fi
  done
  set -- $LIST
  while [ $# -gt 0 ]; do
    V=$1; shift
    case $V in *@kvbf16) C=kvbf16 ;; *) C="" ;; esac
    unit "$V" score own "$C" "${1:-}"
    case $V in qwen38-*) [ "$(echo " $* " | grep -c " ${V%%@*}@")" = 0 ] && purge "$(vinfo "$V" repo)";; esac
  done
  purge "$(vinfo qwen38-bf16 repo)" >/dev/null 2>&1   # only present if Qwen samples were regenerated
fi

# ------------------------------------------------------------------------------------------- stage bos (V1)
GV="gemma4-bf16 gemma4-nvidia-nvfp4 gemma4-cyankiwi-awq gemma4-redhat-nvfp4 gemma4-redhat-fp8"
GG="gemma4-gguf-bf16 gemma4-unsloth-udq4km gemma4-unsloth-udq4kxl"
if has bos; then
  stamp "stage bos"
  BM=$(vinfo gemma4 base_model); BR=$(vinfo gemma4 base_rev)
  ok=1
  if [ ! -f "$W/gemma4/chat.jsonl" ]; then   # run-1 work dir lost: chat/mc files are needed by the GGUF vocab check
    python prepare.py --base "$BM" --revision "$BR" --data data --out "$W/gemma4" || ok=0
  fi
  if [ ! -f "$W/gemma4/ref_bos.jsonl" ]; then
    python prepare.py --base "$BM" --revision "$BR" --data data --out "$W/gemma4" --only ref --ref-name ref_bos.jsonl || ok=0
  fi
  python followup_checks.py refbos --work "$W/gemma4" --prefix "[2]" || ok=0
  if [ $ok = 0 ]; then
    soft "bos-prepare" "ref_bos.jsonl missing or wrong; stage bos skipped"
  else
    set -- $GV $GG
    while [ $# -gt 0 ]; do
      V=$1; shift
      unit "$V" score_refbos ref "" "${1:-}"
      if [ "$V" = gemma4-bf16 ] && [ -f "$R/$V/score_refbos.parquet" ]; then
        python followup_checks.py refbos-nll --score "$R/$V/score_refbos.parquet" || \
          echo "[warn] BF16 NLL on BOS-corrected text is outside the expected range; scores are kept, inspect before use"
      fi
      if [ "$V" = gemma4-gguf-bf16 ] && [ -f "$R/$V/score_refbos.parquet" ]; then
        python followup_checks.py refbos-nll --score "$R/$V/score_refbos.parquet" || echo "[warn] GGUF BF16 NLL out of range"
      fi
      case $V in   # keep what stage v6 needs (RedHat NVFP4, BF16 as the dequant reference) unless it is skipped
        gemma4-redhat-nvfp4|gemma4-bf16) has v6 || purge "$(vinfo "$V" repo)" ;;
        gemma4-unsloth-udq4kxl) purge "$(vinfo "$V" repo)" ;;
        gemma4-gguf-bf16|gemma4-unsloth-udq4km) ;;
        *) purge "$(vinfo "$V" repo)" ;;
      esac
    done
  fi
fi

# ------------------------------------------------------------------------- stage refchat (follow-up 2, refchat.py)
QV="qwen38-bf16 qwen38-fp8 qwen38-unsloth-nvfp4 qwen38-cyankiwi-awq qwen38-radixark-nvfp4 qwen38-nvidia-nvfp4"
QG="qwen38-gguf-bf16 qwen38-unsloth-udq4km qwen38-unsloth-udq4kxl"
needed_by_v6(){ # true while stage v6 still needs the BF16 and RedHat NVFP4 checkpoints in the HF cache
  has v6 && [ "$SKIP_DEQUANT" != 1 ] && \
    ! { [ -f "$R/gemma4-redhat-nvfp4-dq/score.parquet" ] && [ -f "$R/gemma4-redhat-nvfp4-dqfused/score.parquet" ]; }
}
refchat_purge(){ # V: drop the checkpoint once nothing later in the chain needs it (GGUF repos after their last file)
  case $1 in
    gemma4-bf16|gemma4-redhat-nvfp4) needed_by_v6 || purge "$(vinfo "$1" repo)" ;;
    *-gguf-bf16|*-unsloth-udq4km) ;;
    *) purge "$(vinfo "$1" repo)" ;;
  esac
}
refchat_units(){ # variants...: score_refchat for each (skipped when done), BF16 GGUF checked against the rule
  local V
  while [ $# -gt 0 ]; do
    V=$1; shift
    unit "$V" score_refchat ref "" "${1:-}"
    case $V in *-gguf-bf16|qwen38-bf16)
      [ -f "$R/$V/score_refchat.parquet" ] && { python followup_checks.py refchat-rule --score "$R/$V/score_refchat.parquet" \
        || echo "[warn] $V fails the refchat rule (informative only; the rule is decided on gemma4-bf16 under vLLM)"; } ;;
    esac
    refchat_purge "$V"
  done
  return 0
}
if has refchat; then
  stamp "stage refchat"
  BM=$(vinfo gemma4 base_model); BR=$(vinfo gemma4 base_rev)
  DIAG="$R/diag_gemma_ref.json"; DEC="$R/refchat_decision.json"
  F=$(python refchat.py confirmed --decision "$DEC")
  if [ -f "$DEC" ] && [ -z "$F" ]; then
    echo "[refchat] $DEC says not measurable (decided by an earlier launch); stage skipped"
  elif [ ! -f "$W/gemma4/ref.jsonl" ] || [ ! -f "$W/gemma4/chat.jsonl" ]; then
    soft refchat "run-1 $W/gemma4/ref.jsonl or chat.jsonl missing (the wrapped documents must reuse the run-1 ids)"
  else
    if [ -z "$F" ]; then
      if [ ! -f "$DIAG" ]; then
        stamp "refchat diagnostic: gemma4-bf16 (vLLM, eager), 60 documents x 6 formats"
        download "$(vinfo gemma4-bf16 repo)" "$(vinfo gemma4-bf16 revision)" || soft diag "download"
        prefetch gemma4-nvidia-nvfp4
        timeout 1800 python diag_gemma_ref.py --model "$(vinfo gemma4-bf16 repo)" --revision "$(vinfo gemma4-bf16 revision)" \
          --tokenizer "$BM" --tokenizer-revision "$BR" --work "$W/gemma4" --data data --out "$DIAG" 2>&1 \
          | tee "$L/diag_gemma_ref.log"
        rc=${PIPESTATUS[0]}
        pkill -9 -f "EngineCore" 2>/dev/null; sleep 5
        if [ ! -f "$DIAG" ]; then soft diag "rc=$rc and no $DIAG (log $L/diag_gemma_ref.log)"
        elif [ "$rc" -ne 0 ]; then echo "TEARDOWN_CRASH diag rc=$rc after writing $DIAG: treated as completed"; fi
      fi
      if [ -f "$DIAG" ]; then
        PASS=$(python refchat.py passing --diag "$DIAG")
        echo "[refchat] diagnostic: formats passing the rule, in the pre-registered order (reply reply_empty quoted): [$PASS]"
        REJ=""; BROKEN=0
        for X in $PASS; do
          if [ -f "$R/gemma4-bf16/score_refchat.$X.rejected.parquet" ]; then REJ="$REJ $X"; continue; fi
          python refchat.py prepare --base "$BM" --revision "$BR" --work "$W/gemma4" --data data --format "$X" \
            --results "$R" || { soft refchat "prepare $X"; BROKEN=1; break; }
          python followup_checks.py refchat --work "$W/gemma4" --format "$X" || { soft refchat "ids $X"; BROKEN=1; break; }
          unit gemma4-bf16 score_refchat ref "" gemma4-nvidia-nvfp4 || { BROKEN=1; break; }
          if python followup_checks.py refchat-rule --score "$R/gemma4-bf16/score_refchat.parquet"; then F=$X; break; fi
          mv "$R/gemma4-bf16/score_refchat.parquet" "$R/gemma4-bf16/score_refchat.$X.rejected.parquet"
          echo "REFCHAT_REJECTED $X: passed on the diagnostic's 60 documents, fails on all 1,800"
          REJ="$REJ $X"
        done
        if [ -n "$F" ]; then
          python refchat.py decide --out "$DEC" --verdict confirmed --format "$F" --diag "$DIAG" \
            --score "$R/gemma4-bf16/score_refchat.parquet" --rejected "$REJ"
        elif [ $BROKEN = 0 ]; then
          python refchat.py decide --out "$DEC" --verdict not_measurable --diag "$DIAG" --rejected "$REJ"
          echo "REFCHAT_NOT_MEASURABLE: no pre-registered wrapped format passes the rule; Gemma reference-text columns are not measurable for this model"
        fi   # BROKEN: a soft failure interrupted the loop; a relaunch resumes it
      fi
    fi
    if [ -n "$F" ]; then
      echo "[refchat] format $F confirmed on gemma4-bf16 ($DEC)"
      python refchat.py prepare --base "$BM" --revision "$BR" --work "$W/gemma4" --data data --format "$F" --results "$R" \
        && python followup_checks.py refchat --work "$W/gemma4" --format "$F" \
        && refchat_units $GV $GG || soft refchat "gemma4 documents not in format $F"
      if [ "$REFCHAT_QWEN" = 1 ]; then
        QM=$(vinfo qwen38 base_model); QR=$(vinfo qwen38 base_rev)
        python refchat.py prepare --base "$QM" --revision "$QR" --work "$W/qwen38" --data data --format "$F" \
          --results "$R" --base-key qwen38 \
          && python followup_checks.py refchat --work "$W/qwen38" --format "$F" \
          && refchat_units $QV $QG || soft refchat "qwen38 documents"
      fi
    elif ! needed_by_v6; then
      purge "$(vinfo gemma4-bf16 repo)"
    fi
  fi
fi

# --------------------------------------------------------------------------------- stage v6 (RedHat 2.8x, soft)
if has v6; then
  stamp "stage v6"
  [ -n "${SFX_gemma4+x}" ] || ensure_work gemma4 || soft "work-gemma4" "samples"
  SG=$(get_sfx gemma4)
  [ "$SG" = "@regen" ] && unit "gemma4-redhat-nvfp4@regen" score own "" ""
  [ "$SKIP_W4A16" = 1 ] || unit "gemma4-redhat-nvfp4@w4a16" score own w4a16 ""
  # dequantized models: own samples, plus the chat-wrapped reference documents once a format is confirmed (the
  # BOS documents of follow-up 1 are not a valid probe for Gemma 4 it, so score_refbos is no longer run here)
  DQST=score
  [ -n "$(python refchat.py confirmed --decision "$R/refchat_decision.json")" ] && [ -f "$W/gemma4/ref_chat.jsonl" ] \
    && DQST="score,score_refchat"
  if [ "$SKIP_DEQUANT" != 1 ]; then
    if outs_done "$R/gemma4-redhat-nvfp4-dq" "$DQST" && outs_done "$R/gemma4-redhat-nvfp4-dqfused" "$DQST"; then
      echo "[skip] dequantized variants already scored"
    else
      if [ ! -f "$DQ/gemma4-redhat-nvfp4-dq/model.safetensors.index.json" ]; then
        stamp "dequantize RedHat NVFP4"
        # repos are resolved (and downloaded if missing) inside dequant_redhat.py; passing paths from a separate
        # local_files_only lookup here could hand it an empty source directory (IndexError at prefixes[0])
        timeout 3600 python dequant_redhat.py \
          --src-repo "$(vinfo gemma4-redhat-nvfp4 repo)" --src-rev "$(vinfo gemma4-redhat-nvfp4 revision)" \
          --ref-repo "$(vinfo gemma4-bf16 repo)" --ref-rev "$(vinfo gemma4-bf16 revision)" \
          --out-root "$DQ" 2>&1 | tee "$L/dequant.log"
        [ "${PIPESTATUS[0]}" -eq 0 ] || soft "dequant" "see $L/dequant.log"
        [ -f "$DQ/dequant_report.json" ] && cp "$DQ/dequant_report.json" "$R/dequant_report.json"
      fi
      unit gemma4-redhat-nvfp4-dq "$DQST" own bf16model gemma4-redhat-nvfp4-dqfused
      unit gemma4-redhat-nvfp4-dqfused "$DQST" own bf16model ""
    fi
    outs_done "$R/gemma4-redhat-nvfp4-dq" "$DQST" && outs_done "$R/gemma4-redhat-nvfp4-dqfused" "$DQST" && rm -rf "$DQ"
  fi
  purge "$(vinfo gemma4-redhat-nvfp4 repo)"; purge "$(vinfo gemma4-bf16 repo)"
fi

# ---------------------------------------------------------------------------------------------- stage report
if has report; then
  stamp "stage report"
  for B in qwen38 gemma4; do
    python analyze.py --results "$R" --groups --base "$B" > "$L/groups_$B.txt" || { soft "report-$B" "groups"; continue; }
    while read -r REF SUF VARS; do
      [ "$SUF" = - ] && SUF=""
      python analyze.py --results "$R" --ref "$REF" --variants "$VARS" --out "$R/report_${REPORT_TAG}_$B$SUF" | tail -n 30 \
        || soft "report-$B$SUF" "tables"
    done < "$L/groups_$B.txt"
    python analyze.py --results "$R" --pooled --base "$B" --out "$R/report_${REPORT_TAG}_$B" > /dev/null && \
      echo "[report] $R/report_${REPORT_TAG}_$B/pooled.md" || soft "report-$B" "pooled analysis"
  done
  cp "$MAINLOG" "$L/" 2>/dev/null
fi

# ------------------------------------------------------------------------------------------------- package
stamp package
( cd "$ROOT" && find "${R#"$ROOT"/}" "${L#"$ROOT"/}" -type f -newer "$L/.start" ! -name "*.tmp*" ! -name tarball_files.txt \
    > "$L/tarball_files.txt"
  tar czf "$TGZ" -T "$L/tarball_files.txt" && echo "[tgz] $TGZ: $(wc -l < "$L/tarball_files.txt") files, $(du -h "$TGZ" | cut -f1)" ) \
  || soft "package" "tar"
stamp "ALL_DONE failed=[${FAILED# }]"
