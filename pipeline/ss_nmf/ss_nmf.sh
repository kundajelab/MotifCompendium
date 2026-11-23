#!/usr/bin/env bash
#
# ss_nmf.sh — one entry point for every stage of the ss-NMF pipeline
# (python -m MotifCompendium.analysis.ss_nmf.cli, in the MotifCompendium env).
#
# Usage:
#   pipeline/ss_nmf/ss_nmf.sh <command> [extra args passed through to the CLI]
#
# Commands:
#   test      run the ss-NMF tests (tests/ss_nmf)
#   inspect   list shapes / norms of the input .h5 files
#   fit       factorize + assign memberships + diagnostic figures
#             (+ label the basis vectors when MOTIFS is set)
#   annotate  label the basis vectors of existing results (MOTIFS), then
#             redraw the dynseq figures
#   dynseq    DynSeq tracks (obs + reconstruction + basis) and membership means
#   alpha     derive alpha by bi-cross-validation (prints a recommended alpha)
#   check     verify the reference sequence is aligned to the attributions
#   all       fit + dynseq
#   help      this message
#
# Everything is configurable by environment variable:
#   PROJECT_DIR     data + results root       (default: .../cmyun/pleiotropy)
#   DATA_DIR        input .h5 directory       (default: $PROJECT_DIR/data/test)
#   OUT_DIR         results directory         (default: $PROJECT_DIR/results/test)
#   FASTA           reference genome FASTA    (default: hg38 below; needs a .fai)
#   HEADS           heads to model            (default: "profile counts")
#   MAX_COMPONENTS  largest M in the sweep    (default: 8)
#   MIN_SCORE       raw |SHAP| noise floor    (default: the CLI default, 0.01)
#   MIN_PEAK_SCORE  drop experiments peaking below this (default: 0.05)
#   ALPHA           penalty per basis vector, fraction of |X|^2 (default: 0.05)
#   MIN_SIMILARITY  step M down while two basis vectors have cosine
#                   similarity >= this; also the cluster-merge threshold
#                   (default: 0.95; "none" turns it off)
#   MEMBERSHIP_CLEANUP  none (default), kmeans, merge or kmeans+merge
#   N_RESTARTS      restarts per M            (default: 3)
#   PER_CLUSTER     dynseq tracks per membership (default: 2)
#   MAX_TRACKS      dynseq track cap          (default: 24)
#   MOTIFS          reference motifs to label the basis vectors with: a PFM or
#                   MEME file, a TF-MoDISco .h5 or a MotifCompendium .mc
#                   (default: none, i.e. no annotation)
#   MOTIF_LABEL_COL label column of a .mc reference (default: name)
#   SHAP_TYPE       hypothetical (default; annotation then projects with FASTA)
#                   or projected (scores already projected; no FASTA needed)
#   DEVICE          cpu (default), cuda, cuda:K, or cuda:0,cuda:1 (one worker each)
#   DTYPE           float64 (default) or float32
#   BATCH_SIZE      regions per padded batch (default: automatic)
#   N_JOBS          CPU worker processes (default: 1)
#   COMBINED        1 = one results.h5 + concatenated CSVs instead of per-region files
#   CONDA_ENV       conda environment with MotifCompendium's dependencies
#                   (default: motifcompendium-v1; the repository's
#                   environment.yml creates one named motifcompendium)
#
# The code is this checkout's src/ (put first on PYTHONPATH).
#
# Examples:
#   pipeline/ss_nmf/ss_nmf.sh all
#   OUT_DIR=/tmp/run1 ALPHA=0.1 pipeline/ss_nmf/ss_nmf.sh fit
#   pipeline/ss_nmf/ss_nmf.sh fit --max-components 12 --init kmeans
#   pipeline/ss_nmf/ss_nmf.sh dynseq --color-by base
#   MOTIFS=/path/to/MotifCompendium-Database-Human.meme.txt pipeline/ss_nmf/ss_nmf.sh all
#   MOTIFS=/path/to/compendium.mc MOTIF_LABEL_COL=readable_name pipeline/ss_nmf/ss_nmf.sh annotate
#   DATA_DIR=/path/to/other/h5s pipeline/ss_nmf/ss_nmf.sh alpha
#
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CLI=MotifCompendium.analysis.ss_nmf.cli
# the code lives in $SRC/src; data and results stay in the project dir
PROJECT_DIR="${PROJECT_DIR:-/oak/stanford/groups/akundaje/cmyun/pleiotropy}"

DATA_DIR="${DATA_DIR:-$PROJECT_DIR/data/test}"
OUT_DIR="${OUT_DIR:-$PROJECT_DIR/results/test}"
FASTA="${FASTA:-/oak/stanford/groups/akundaje/cmyun/chromatlas/reference/hg38/hg38.fa}"
HEADS="${HEADS:-profile counts}"
MAX_COMPONENTS="${MAX_COMPONENTS:-8}"
MIN_SCORE="${MIN_SCORE:-}"
MIN_PEAK_SCORE="${MIN_PEAK_SCORE:-}"
ALPHA="${ALPHA:-}"
MIN_SIMILARITY="${MIN_SIMILARITY:-}"
MEMBERSHIP_CLEANUP="${MEMBERSHIP_CLEANUP:-none}"
N_RESTARTS="${N_RESTARTS:-3}"
PER_CLUSTER="${PER_CLUSTER:-2}"
MAX_TRACKS="${MAX_TRACKS:-24}"
MOTIFS="${MOTIFS:-}"
MOTIF_LABEL_COL="${MOTIF_LABEL_COL:-name}"
SHAP_TYPE="${SHAP_TYPE:-hypothetical}"
DEVICE="${DEVICE:-cpu}"
DTYPE="${DTYPE:-float64}"
BATCH_SIZE="${BATCH_SIZE:-}"
N_JOBS="${N_JOBS:-1}"
COMBINED="${COMBINED:-}"
CONDA_ENV="${CONDA_ENV:-motifcompendium-v1}"
CONDA_SH="${CONDA_SH:-/oak/stanford/groups/akundaje/cmyun/software/miniconda3/etc/profile.d/conda.sh}"

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

activate_env() {
    [ -f "$CONDA_SH" ] || die "conda profile not found: $CONDA_SH (set CONDA_SH)"
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    conda activate "$CONDA_ENV" 2>/dev/null || die \
        "conda env '$CONDA_ENV' not found — create it from $SRC/environment.yml (see $SRC/README.md), or set CONDA_ENV"
    export PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}"
}

require_inputs() {
    [ -d "$DATA_DIR" ] || die "DATA_DIR does not exist: $DATA_DIR"
    compgen -G "$DATA_DIR"/*.h5 >/dev/null || die "no .h5 files in $DATA_DIR"
}

require_fasta() {
    [ -f "$FASTA" ]      || die "FASTA not found: $FASTA (set FASTA=...)"
    [ -f "$FASTA.fai" ]  || die "missing index $FASTA.fai — run: samtools faidx $FASTA"
}

alpha_flag() { [ -n "$ALPHA" ] && printf -- '--alpha %s' "$ALPHA"; }
similarity_flag() {
    [ -n "$MIN_SIMILARITY" ] && printf -- '--min-similarity %s ' "$MIN_SIMILARITY"
    printf -- '--membership-cleanup %s' "$MEMBERSHIP_CLEANUP"
    return 0
}
shap_flag() {
    case "$SHAP_TYPE" in
        hypothetical) printf -- '--hypothetical-shap' ;;
        projected)    printf -- '--projected-shap' ;;
        *) die "SHAP_TYPE must be hypothetical or projected, got '$SHAP_TYPE'" ;;
    esac
}
batch_flags() {
    printf -- '--device %s --dtype %s --n-jobs %s ' "$DEVICE" "$DTYPE" "$N_JOBS"
    [ -n "$BATCH_SIZE" ] && printf -- '--batch-size %s ' "$BATCH_SIZE"
    [ -n "$COMBINED" ] && printf -- '--combined-output '
    return 0
}
annotate_flags() {
    [ -n "$MOTIFS" ] && printf -- '--annotate %s --annotate-label-col %s --fasta %s' \
        "$MOTIFS" "$MOTIF_LABEL_COL" "$FASTA"
}
require_motifs() {
    [ -n "$MOTIFS" ] || die "set MOTIFS to a PFM/MEME file, TF-MoDISco .h5 or .mc"
    [ -f "$MOTIFS" ] || die "MOTIFS not found: $MOTIFS"
}
threshold_flags() {
    [ -n "$MIN_SCORE" ] && printf -- '--min-score %s ' "$MIN_SCORE"
    [ -n "$MIN_PEAK_SCORE" ] && printf -- '--min-peak-score %s ' "$MIN_PEAK_SCORE"
}

cmd_test()    { activate_env; log "pytest"; python -m pytest -q "$SRC/tests/ss_nmf" "$@"; }
cmd_inspect() { activate_env; require_inputs; log "inspecting $DATA_DIR"
                python -m "$CLI" inspect -i "$DATA_DIR" "$@"; }

cmd_fit() {
    activate_env; require_inputs
    if [ -n "$MOTIFS" ]; then
        require_motifs
        [ "$SHAP_TYPE" = projected ] || require_fasta
    fi
    log "fitting -> $OUT_DIR"
    # shellcheck disable=SC2046,SC2086
    python -u -m "$CLI" run \
        $(shap_flag) "$DATA_DIR" --outdir "$OUT_DIR" \
        --head $HEADS --max-components "$MAX_COMPONENTS" \
        --n-restarts "$N_RESTARTS" $(alpha_flag) $(similarity_flag) $(threshold_flags) \
        $(batch_flags) $(annotate_flags) --plots "$@"
}

cmd_annotate() {
    activate_env; require_motifs
    [ "$SHAP_TYPE" = projected ] || require_fasta
    [ -d "$OUT_DIR" ] || die "no results in $OUT_DIR — run '$0 fit' first"
    log "labelling basis vectors against $MOTIFS"
    python -u -m "$CLI" annotate -m "$OUT_DIR" -r "$MOTIFS" -f "$FASTA" -i "$DATA_DIR" \
        --label-col "$MOTIF_LABEL_COL" --out-csv "$OUT_DIR/basis_annotation.csv" "$@"
    cmd_dynseq
}

cmd_dynseq() {
    activate_env; require_inputs; require_fasta
    [ -d "$OUT_DIR" ] || die "no results in $OUT_DIR — run '$0 fit' first"
    local fig="$OUT_DIR/dynseq"
    log "dynseq: tracks + reconstruction + basis -> $fig"
    python -u -m "$CLI" dynseq -m "$OUT_DIR" -f "$FASTA" -i "$DATA_DIR" \
        -o "$fig" --per-cluster "$PER_CLUSTER" --max-tracks "$MAX_TRACKS" --quiet "$@"
    log "dynseq: one mean track per membership"
    python -u -m "$CLI" dynseq -m "$OUT_DIR" -f "$FASTA" -i "$DATA_DIR" \
        -o "$fig" --aggregate --no-reconstruct --quiet "$@"
    printf 'wrote %s figures to %s\n' "$(find "$fig" -name '*.png' | wc -l)" "$fig"
}

cmd_check() {
    activate_env; require_inputs; require_fasta
    [ -d "$OUT_DIR" ] || die "no results in $OUT_DIR — run '$0 fit' first"
    log "sequence/attribution alignment check"
    python -u -m "$CLI" dynseq -m "$OUT_DIR" -f "$FASTA" -i "$DATA_DIR" \
        --check-offsets "$@"
}

cmd_alpha() {
    activate_env; require_inputs
    local dir="$OUT_DIR/alpha"
    log "bi-cross-validating alpha (this is the slow one) -> $dir"
    mkdir -p "$dir"
    # shellcheck disable=SC2086
    python -u -m "$CLI" alpha -i "$DATA_DIR" --head $HEADS \
        --max-components "$MAX_COMPONENTS" $(threshold_flags) \
        --out-csv "$dir/alpha_recommendation.csv" --cv-csv "$dir/bcv" "$@"
}

cmd_all() { cmd_fit; cmd_dynseq; }

cmd_help() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; $d'; }

main() {
    local cmd="${1:-help}"
    shift || true
    case "$cmd" in
        test)     cmd_test "$@" ;;
        inspect)  cmd_inspect "$@" ;;
        fit)      cmd_fit "$@" ;;
        annotate) cmd_annotate "$@" ;;
        dynseq)   cmd_dynseq "$@" ;;
        check)    cmd_check "$@" ;;
        alpha)    cmd_alpha "$@" ;;
        all)      cmd_all "$@" ;;
        help|-h|--help) cmd_help ;;
        *)        printf 'unknown command: %s\n\n' "$cmd" >&2; cmd_help; exit 2 ;;
    esac
}

main "$@"
