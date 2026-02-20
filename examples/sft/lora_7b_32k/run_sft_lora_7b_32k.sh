#!/bin/bash
# =============================================================================
# LoRA SFT: Qwen3-8B, 32k context, 2x 96GB GPUs
# Multi-turn conversation data (SWE-Gym)
#
# Step 1: Convert JSONL to Parquet (run once)
#   python examples/sft/lora_7b_32k/convert_jsonl_to_parquet.py \
#       --input output/sft/swegym-lites.jsonl \
#       --train_output output/sft/swegym-lites-train.parquet \
#       --val_output output/sft/swegym-lites-val.parquet \
#       --val_ratio 0.05
#
# Step 2: Run this script
#   bash examples/sft/lora_7b_32k/run_sft_lora_7b_32k.sh
# =============================================================================
set -x

# ======================== GPU 配置 ========================
NPROC_PER_NODE=2                                        # 2 张 96GB 卡

# ======================== 模型配置 ========================
MODEL=Qwen/Qwen3-8B
SAVE_DIR=checkpoints/sft-lora-qwen3-8b-32k

# ======================== 数据配置 ========================
TRAIN_FILES=output/sft/swegym-lites-train.parquet
VAL_FILES=output/sft/swegym-lites-val.parquet
MAX_LENGTH=32768                       # 64k 上下文

# ======================== LoRA 配置 ========================
LORA_RANK=16
LORA_ALPHA=32
TARGET_MODULES=all-linear

# ======================== 训练超参 ========================
LR=1e-5
TOTAL_EPOCHS=2
MICRO_BS=1
TRAIN_BATCH_SIZE=64

# ======================== 启动训练 ========================
torchrun --standalone --nnodes=1 --nproc_per_node=$NPROC_PER_NODE \
    -m verl.trainer.fsdp_sft_trainer \
    \
    data.train_files=$TRAIN_FILES \
    data.val_files=$VAL_FILES \
    data.micro_batch_size_per_gpu=$MICRO_BS \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.max_length=$MAX_LENGTH \
    data.truncation=right \
    \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    +data.ignore_input_ids_mismatch=true \
    \
    model.partial_pretrain=$MODEL \
    model.lora_rank=$LORA_RANK \
    model.lora_alpha=$LORA_ALPHA \
    model.target_modules=$TARGET_MODULES \
    model.enable_gradient_checkpointing=True \
    model.trust_remote_code=True \
    \
    optim.lr=$LR \
    optim.weight_decay=0.01 \
    optim.lr_scheduler=cosine \
    optim.lr_warmup_steps_ratio=0.1 \
    optim.clip_grad=1.0 \
    \
    trainer.default_local_dir=$SAVE_DIR \
    trainer.project_name=sft-lora-qwen3-8b \
    trainer.experiment_name=qwen3-8b-lora-r${LORA_RANK}-64k-swegym \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.logger=console \
    trainer.save_freq=3 \
    trainer.seed=1
