#!/bin/bash
set -e

# ==============================
# Expert Utilization Check @ Epoch 44
# ==============================
CHECKPOINT="/home/aiswjtu/hl/image_restoration/20260624_IR/MoDERIR/checkpoints/2026_06_24_19_42_05/epoch=124-step=203250.ckpt"
DATA_DIR="/home/aiswjtu/hl/image_restoration/dataset/CDD11"
LOG_DIR="/home/aiswjtu/hl/image_restoration/20260624_IR/MoDERIR/test_log"
mkdir -p "$LOG_DIR"

# 只需跑一个代表性子集即可诊断路由健康度
# low_haze_rain 包含三种退化混合，最能暴露路由分化能力
TRAINSET="CDD11_rain"
LOG_FILE="${LOG_DIR}/expert_util_epoch125_$(date +%Y%m%d_%H%M%S).log"

echo "=== Expert Utilization Check ===" | tee "$LOG_FILE"
echo "Checkpoint: $CHECKPOINT" | tee -a "$LOG_FILE"
echo "Trainset:   $TRAINSET" | tee -a "$LOG_FILE"
echo "Start:      $(date)" | tee -a "$LOG_FILE"
echo "--------------------------------" | tee -a "$LOG_FILE"

python evaluate.py \
    --model model_s \
    --checkpoint_id "$CHECKPOINT" \
    --trainset "$TRAINSET" \
    --benchmarks cdd11 \
    --de_type denoise_15 denoise_25 denoise_50 dehaze derain deblur synllie \
    --data_file_dir "$DATA_DIR" \
    --modra_num_experts 4 \
    2>&1 | tee -a "$LOG_FILE"

echo "--------------------------------" | tee -a "$LOG_FILE"
echo "End: $(date)" | tee -a "$LOG_FILE"
echo "Log saved to: $LOG_FILE"