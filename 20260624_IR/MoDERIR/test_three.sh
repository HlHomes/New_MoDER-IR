#!/bin/bash

set -e  # 遇错退出（可选）


# ==============================
# Test Three: derain / dehaze / denoise
# ==============================

model="model"
de_type="dehaze derain denoise_15 denoise_25 denoise_50"
checkpoint_id_base="/home/aiswjtu/hl/image_restoration/20260618_IR/MoDERIR/result/three_checkpoints/2026_06_18_15_47_46/epoch=64-step=289315.ckpt"
data_file_dir="/home/aiswjtu/hl/image_restoration/dataset/AIO_data"


log_dir="/home/aiswjtu/hl/image_restoration/20260618_IR/MoDERIR/test_log"
mkdir -p "$log_dir"


three_log="${log_dir}/epoch_49_20260618_MoDERIR_three_test_$(date +%Y%m%d_%H%M%S).log"
echo "Starting Test Three..." | tee "$three_log"

# 注意：denoise 的三个子任务合并为一个 benchmarks 参数
benchmarks_list=("dehaze" "derain" "denoise_15 denoise_25 denoise_50")

for benchmarks in "${benchmarks_list[@]}"; do
    {
        echo "========================"
        echo "Running: --benchmarks $benchmarks"
        echo "Start time: $(date)"
        echo "------------------------"
    } | tee -a "$three_log"

    python test.py \
        --model "$model" \
        --benchmarks $benchmarks \
        --checkpoint_id "${checkpoint_id_base}" \
        --data_file_dir "${data_file_dir}" \
        --de_type $de_type 2>&1 | tee -a "$three_log"

    {
        echo "End time: $(date)"
        echo ""
    } | tee -a "$three_log"
done

echo "Test Three completed. Log saved to $three_log"

