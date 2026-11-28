#!/usr/bin/env bash
# Sequential single-GPU nuScenes training/evaluation for CSBA V1-V8.
# Run with the project's training environment activated (for example: conda activate lion).
set -Eeuo pipefail

usage() {
    cat <<'EOF'
用法：bash tools/scripts/run_nusc_ablations.sh [--dry-run] [--stop-on-error]

默认依次运行 V1-V8，每组 batch_size=1、16 epoch，固定随机种子，结束后评估最终 epoch。
默认显式使用 nuScenes v1.0-mini，不修改算法或 YAML。

环境变量：
  GPU=0                    使用的单张 GPU
  PYTHON_BIN=python        已安装训练依赖的 Python
  VERSIONS="1 2 3 4 5 6 7 8"   选择版本，可用空格或逗号分隔
  BATCH_SIZE=1 EPOCHS=16 WORKERS=4
  RUN_TAG=实验名            默认生成带时间戳的新实验名；复用同名可续跑
  DATA_ROOT=/path/to/nuscenes  可选，包含 v1.0-mini/v1.0-trainval 的父目录
  NUSC_VERSION=v1.0-mini     显式覆盖 DATA_CONFIG.VERSION
  DRY_RUN=1                只打印命令，不训练、不创建输出目录
  STOP_ON_ERROR=1          任一版本失败即停止；默认记录失败并继续

示例：
  bash tools/scripts/run_nusc_ablations.sh --dry-run
  GPU=0 bash tools/scripts/run_nusc_ablations.sh
  RUN_TAG=nusc_ablations_20261022_200000 VERSIONS="4 5 6 7 8" bash tools/scripts/run_nusc_ablations.sh

同名续跑请使用相同训练参数。已完成最终轮评估的版本会跳过；其他版本由 train.py 自动加载本版本目录的 checkpoint。
EOF
}

DRY_RUN="${DRY_RUN:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"
while (($#)); do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --stop-on-error) STOP_ON_ERROR=1 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '未知参数：%s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EPOCHS="${EPOCHS:-16}"
WORKERS="${WORKERS:-4}"
RUN_TAG="${RUN_TAG:-nusc_ablations_$(date +%Y%m%d_%H%M%S)}"
VERSIONS="${VERSIONS:-1 2 3 4 5 6 7 8}"
DATA_ROOT="${DATA_ROOT:-}"
NUSC_VERSION="${NUSC_VERSION:-v1.0-mini}"

for value in "$BATCH_SIZE" "$EPOCHS"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { printf 'BATCH_SIZE/EPOCHS 必须为正整数。\n' >&2; exit 2; }
done
[[ "$WORKERS" =~ ^(0|[1-9][0-9]*)$ ]] || { printf 'WORKERS 必须为非负整数。\n' >&2; exit 2; }
[[ "$DRY_RUN" =~ ^[01]$ && "$STOP_ON_ERROR" =~ ^[01]$ ]] || { printf 'DRY_RUN/STOP_ON_ERROR 只能为 0 或 1。\n' >&2; exit 2; }
[[ "$RUN_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { printf 'RUN_TAG 只能包含字母、数字、下划线、点和短横线，且以字母/数字开头。\n' >&2; exit 2; }
[[ -n "$GPU" && "$GPU" != *,* ]] || { printf '此脚本使用单张 GPU；请指定一个 GPU 编号或 UUID。\n' >&2; exit 2; }
command -v "$PYTHON_BIN" >/dev/null || { printf '找不到 Python：%s\n' "$PYTHON_BIN" >&2; exit 2; }
# Resolve executable/data paths before switching to tools/, where YAML base paths are relative.
PYTHON_BIN="$(command -v "$PYTHON_BIN")"
[[ "$PYTHON_BIN" = /* ]] || PYTHON_BIN="$(realpath -- "$PYTHON_BIN")"
if [[ -n "$DATA_ROOT" ]]; then
    DATA_ROOT="$(realpath -m -- "$DATA_ROOT")"
fi
read -r -a version_list <<< "${VERSIONS//,/ }"
((${#version_list[@]})) || { printf 'VERSIONS 不能为空。\n' >&2; exit 2; }
declare -A seen=()
for version in "${version_list[@]}"; do
    [[ "$version" =~ ^[1-8]$ && ! -v "seen[$version]" ]] || { printf '版本必须为不重复的 1–8：%s\n' "$version" >&2; exit 2; }
    seen[$version]=1
    [[ -f "$PROJECT_DIR/tools/cfgs/CSBA_ablations/nusc_v${version}.yaml" ]] || { printf '缺少 V%s 配置。\n' "$version" >&2; exit 2; }
done

cd -- "$PROJECT_DIR/tools"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONUNBUFFERED=1
trap 'printf "\n已中断，复用 RUN_TAG=%s 可续跑。\n" "$RUN_TAG" >&2; exit 130' INT
trap 'printf "\n已终止，复用 RUN_TAG=%s 可续跑。\n" "$RUN_TAG" >&2; exit 143' TERM

log_dir="$PROJECT_DIR/output/nusc_ablation_runs/$RUN_TAG"
attempt_id="$(date +%Y%m%d_%H%M%S)_$$"
summary="$log_dir/summary_${attempt_id}.tsv"
if (( ! DRY_RUN )); then
    mkdir -p -- "$log_dir"
    printf 'version\tstatus\texit_code\tseconds\tlog\n' > "$summary"
fi
printf 'RUN_TAG=%s\nGPU=%s  batch_size=%s  epochs=%s  workers=%s\n' "$RUN_TAG" "$GPU" "$BATCH_SIZE" "$EPOCHS" "$WORKERS"
printf '版本：%s\n数据版本：%s\n' "${version_list[*]}" "$NUSC_VERSION"

failures=0
for version in "${version_list[@]}"; do
    config="cfgs/CSBA_ablations/nusc_v${version}.yaml"
    output_dir="$PROJECT_DIR/output/cfgs/CSBA_ablations/nusc_v${version}/$RUN_TAG"
    log_file="$log_dir/v${version}_${attempt_id}.log"
    command_args=("$PYTHON_BIN" -u train.py
        --cfg_file "$config" --extra_tag "$RUN_TAG"
        --batch_size "$BATCH_SIZE" --epochs "$EPOCHS" --workers "$WORKERS"
        --fix_random_seed --ckpt_save_interval 1 --max_ckpt_save_num 5
        # train.py evaluates epochs >= epochs-num_epochs_to_eval; 0 selects the final epoch only.
        --num_epochs_to_eval 0 --max_waiting_mins 0)
    overrides=()
    [[ -z "$DATA_ROOT" ]] || overrides+=(DATA_CONFIG.DATA_PATH "$DATA_ROOT")
    [[ -z "$NUSC_VERSION" ]] || overrides+=(DATA_CONFIG.VERSION "$NUSC_VERSION")
    if ((${#overrides[@]})); then
        command_args+=(--set "${overrides[@]}")
    fi
    printf '\n[V%s] 输出：%s\n命令：' "$version" "$output_dir"
    printf '%q ' "${command_args[@]}"
    printf '\n'
    if (( DRY_RUN )); then
        continue
    fi

    # repeat_eval_ckpt otherwise waits forever when every eligible checkpoint
    # is already recorded (first_eval stays True). Check its final-epoch record.
    eval_record="$output_dir/eval/eval_with_train/eval_list_val.txt"
    if [[ -f "$output_dir/ckpt/checkpoint_epoch_${EPOCHS}.pth" && -f "$eval_record" ]] &&
        awk -v epoch="$EPOCHS" '$1 == epoch {done=1} END {exit !done}' "$eval_record"; then
        printf '[V%s] 已完成第 %s 轮训练和评估，跳过。\n' "$version" "$EPOCHS"
        printf '%s\tSKIPPED\t0\t0\t%s\n' "$version" "$eval_record" >> "$summary"
        continue
    fi

    started=$SECONDS
    if "${command_args[@]}" 2>&1 | tee "$log_file"; then
        status=0
    else
        pipeline_status=("${PIPESTATUS[@]}")
        status="${pipeline_status[0]}"
        if (( status == 0 )); then status="${pipeline_status[1]}"; fi
    fi
    elapsed=$((SECONDS - started))
    if (( status == 0 )); then
        printf '%s\tOK\t0\t%s\t%s\n' "$version" "$elapsed" "$log_file" >> "$summary"
        printf '[V%s] 完成，耗时 %s 秒。\n' "$version" "$elapsed"
    else
        printf '%s\tFAILED\t%s\t%s\t%s\n' "$version" "$status" "$elapsed" "$log_file" >> "$summary"
        printf '[V%s] 失败，退出码 %s；日志：%s\n' "$version" "$status" "$log_file" >&2
        failures=$((failures + 1))
        if (( status == 130 || status == 143 )); then exit "$status"; fi
        if (( STOP_ON_ERROR )); then break; fi
    fi
done

if (( DRY_RUN )); then
    printf '\n命令预览完成，未启动训练。\n'
else
    printf '\n运行汇总：%s\n失败数：%s\n' "$summary" "$failures"
    (( failures == 0 )) || exit 1
fi
