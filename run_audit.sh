#!/bin/bash
# ML-QuantBench chain on one GPU machine, run from this directory (data/*.jsonl built by build_data.py).
# Resumable: every stage writes one file per checkpoint and is skipped when present, so rerunning after an interruption
# continues where it stopped. One process per checkpoint (GPU memory is freed between them); weights of a quantized
# checkpoint are deleted after its run, the BF16 reference is kept until its base model is finished.
#
#   BASES="qwen38 gemma4" VARIANTS="" bash run_audit.sh >> qb.log 2>&1     # VARIANTS empty = all of a base
#   SMOKE=1 VARIANTS="qwen38-bf16 qwen38-nvidia-nvfp4" bash run_audit.sh            # 4 rows per language and file
# Markers: "=== [time] stage", VARIANT_FAILED (non-fatal), STAGE_FAILED (fatal), ALL_DONE.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
QB=$PWD
export HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false
BASES=${BASES:-"qwen38 gemma4"}
VARIANTS=${VARIANTS:-}
R=${R:-$QB/results_raw}
W=${W:-$QB/work}
VTIMEOUT=${VTIMEOUT:-10800}
LIMIT=0
[ "$SMOKE" = 1 ] && { LIMIT=4; R=$QB/results_smoke; W=$QB/work_smoke; VTIMEOUT=3600; }
stamp(){ echo "=== [$(date '+%F %T')] $*"; }
stamp start
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
FAILED=""

vinfo(){ python - "$1" "$2" <<'EOF'
import sys
from variants import VARIANTS, BASES
v = VARIANTS[sys.argv[1]] if sys.argv[1] in VARIANTS else None
key = sys.argv[2]
if key == "list":
    print(" ".join(n for n, x in VARIANTS.items() if x["base"] == sys.argv[1]))
elif key in ("base_model", "base_rev"):
    b = BASES[sys.argv[1]]; print(b["model"] if key == "base_model" else b["revision"])
else:
    print(v.get(key, "") if v else "")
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

purge(){ # repo: drop its weights from the HF cache (keeps disk bounded)
  python - "$1" <<'EOF'
import sys
from huggingface_hub import scan_cache_dir
c = scan_cache_dir()
h = [r.commit_hash for repo in c.repos if repo.repo_id == sys.argv[1] for r in repo.revisions]
if h:
    s = c.delete_revisions(*h); print(f"[purge] {sys.argv[1]} frees {s.expected_freed_size_str}"); s.execute()
EOF
}

for B in $BASES; do
  BM=$(vinfo "$B" base_model); BR=$(vinfo "$B" base_rev)
  stamp "prepare $B"
  [ -f "$W/$B/prepare.json" ] || python prepare.py --base "$BM" --revision "$BR" --data data --out "$W/$B" --limit "$LIMIT" \
    || { stamp "STAGE_FAILED prepare $B"; exit 1; }
  ALL=$(vinfo "$B" list)
  REF="$B-bf16"
  SEL=$(for V in $ALL; do { [ -z "$VARIANTS" ] || echo " $VARIANTS " | grep -q " $V "; } && echo "$V"; done)
  for V in $ALL; do
    [ -n "$VARIANTS" ] && ! echo " $VARIANTS " | grep -q " $V " && continue
    # prefetch the next selected checkpoint while this one runs (downloads are network-bound; HF file locks make the
    # foreground download of the next variant wait for, then reuse, the background one)
    NEXT=$(echo "$SEL" | awk -v v="$V" 'f{print; exit} $0==v{f=1}')
    [ -n "$NEXT" ] && { download "$(vinfo "$NEXT" repo)" "$(vinfo "$NEXT" revision)" "$(vinfo "$NEXT" file)" > /dev/null 2>&1 & }
    RT=$(vinfo "$V" runtime); REPO=$(vinfo "$V" repo); REV=$(vinfo "$V" revision); FILE=$(vinfo "$V" file)
    STAGES="score,mc,mgsm,fidelity"; [ "$V" = "$REF" ] && STAGES="sample,score,mc,mgsm,fidelity"
    if [ -f "$R/$V/fidelity.parquet" ] && [ -f "$R/$V/score.parquet" ]; then echo "[skip] $V done"; continue; fi
    stamp "run $V ($RT)"
    download "$REPO" "$REV" "$FILE" || { echo "VARIANT_FAILED $V download"; FAILED="$FAILED $V"; continue; }
    if [ "$RT" = vllm ]; then
      timeout "$VTIMEOUT" python qb_vllm.py --model "$REPO" --revision "$REV" --tokenizer "$BM" --tokenizer-revision "$BR" --name "$V" \
        --work "$W/$B" --out "$R/$V" --stages "$STAGES" ${QB_EXTRA:-}
      rc=$?
    else
      timeout "$VTIMEOUT" python qb_gguf.py --repo "$REPO" --revision "$REV" --file "$FILE" --name "$V" \
        --tokenizer "$BM" --work "$W/$B" --out "$R/$V" --stages "$STAGES"
      rc=$?
    fi
    pkill -9 -f "EngineCore" 2>/dev/null; pkill -9 -f "llama-server" 2>/dev/null; sleep 5
    [ $rc -ne 0 ] && { echo "VARIANT_FAILED $V rc=$rc"; FAILED="$FAILED $V"; [ "$V" = "$REF" ] && { stamp "STAGE_FAILED reference $V"; exit 1; }; }
    [ "$V" != "$REF" ] && [ "$RT" = vllm ] && purge "$REPO"
  done
  stamp "lid $B"
  python -c "import fasttext" 2>/dev/null || uv pip install -q fasttext 2>&1 | tail -1
  python lid.py --results "$R" || echo "LID_FAILED (fidelity column left empty)"
  stamp "analyze $B"
  # vLLM checkpoints vs vLLM BF16 (+ the BF16 GGUF as an engine-difference row); GGUF quants vs the BF16 GGUF
  GREF="$B-gguf-bf16"
  DONE=$(for V in $ALL; do [ "$V" != "$REF" ] && [ "$(vinfo "$V" runtime)" = vllm -o "$V" = "$GREF" ] && [ -f "$R/$V/score.parquet" ] && printf "%s," "$V"; done)
  [ -n "$DONE" ] && python analyze.py --results "$R" --ref "$REF" --variants "$DONE" --out "$R/report_$B" | tail -n 25
  DONE=$(for V in $ALL; do [ "$V" != "$GREF" ] && [ "$(vinfo "$V" runtime)" = gguf ] && [ -f "$R/$V/score.parquet" ] && printf "%s," "$V"; done)
  [ -n "$DONE" ] && [ -f "$R/$GREF/score.parquet" ] && python analyze.py --results "$R" --ref "$GREF" --variants "$DONE" --out "$R/report_${B}_gguf" | tail -n 25
  [ "$SMOKE" = 1 ] || { purge "$BM"; purge "$(vinfo "$GREF" repo)"; }
done
tar czf "${TGZ:-$QB/qb_results.tgz}" -C "$(dirname "$R")" "$(basename "$R")" --exclude "*.tmp*"
stamp "ALL_DONE failed=[${FAILED# }]"
