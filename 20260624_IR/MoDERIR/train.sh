#!/bin/bash

# 设置可见的 GPU 设备
# export CUDA_VISIBLE_DEVICES=2,3

# 运行训练脚本
# All-in_One Three

# python train2.py \
#     --model model \
#     --batch_size 8 \
#     --de_type denoise_15 denoise_25 denoise_50 dehaze derain \
#     --trainset standard \
#     --num_gpus 4 \
#     --epochs 150 \
#     --data_file_dir /home/chujielie/hl/dataset/image_restoration_data/AIOData/ \
#     --ckpt_dir /home/chujielie/hl/20260617_IR/results/20260617_experiment/20260617_IR/three_checkpoints 

# --resume_from /data/project/All-in-One_image_restoration/Train/experiment/20251218_experiment/20251215_cpMoCE_IR_Rectiformer/RectiFormer_three_checkpoints/2025_12_18_20_02_21



#All-in_One Five
# python train.py \
#     --model model \
#     --batch_size 16 \
#     --de_type denoise_15 denoise_25 denoise_50 dehaze derain deblur synllie  \
#     --trainset standard \
#     --num_gpus 4 \
#     --epochs 120 \
#     --data_file_dir /data/project/All-in-One_image_restoration/img_restoration_data/all_in_one_data \
#     --ckpt_dir /data/project/All-in-One_image_restoration/Train/train_log_checkpoints/20260104_CG_IR/five_checkpoints 





#All-in_One CDD11

python train.py \
    --model model_s \
    --batch_size 4 \
    --de_type denoise_15 denoise_25 denoise_50 dehaze derain  \
    --trainset CDD11_all \
    --patch_size 256 \
    --num_gpus 4 \
    --epochs 200 \
    --data_file_dir  /home/chujielie/hl/dataset/image_restoration_data/cdd11 \
#     --ckpt_dir /data/project/All-in-One_image_restoration/Train/train_log_checkpoints/20251230_experiment/20251230_CG_IR_AGF_useGroupNorm/CDD11_checkpoints

