#!/bin/bash

BASE_DIR=/workspace/verl/recipe/code_reasoning_grpo

# export PATH="/mnt/data/jiangxue/miniconda3/envs/verl_sglang/bin:$PATH"
# export SWANLAB_API_KEY=7lX4DqXrlPPuAtyZLxGdR
export WANDB_API_KEY=bd4608f425b39763e03f31cabee01cffceb427ea
model_path="Qwen/Qwen2.5-Coder-7B-Instruct"
# model_path="Qwen/Qwen2.5-Coder-7B-Instruct"

# actor_model_path="mliu444/CodeReasoning"
critic_model_path="Qwen/Qwen2.5-Coder-7B-Instruct"
project_name="code_reasoning_ppo_coder"
experiment_name="ppo_livecodebench_eval"

mixed_train_file=$BASE_DIR/data/mixed_train_coder_v2_ratio_16347_25276.parquet
val_files=$BASE_DIR/data/merged_benchmark.parquet

LOG_DIR="logs/$project_name"
mkdir -p "$LOG_DIR"
LOG_PATH="$LOG_DIR/${experiment_name}.log"

custom_reward_path=/workspace/verl/recipe/code_reasoning_grpo/reward/code_reasoning_reward_function.py

adv_estimator=gae

python -m recipe.code_reasoning_grpo.main_code_reasoning_grpo \
    algorithm.adv_estimator=$adv_estimator \
    data.train_files="$mixed_train_file" \
    data.val_files="$val_files" \
    data.train_batch_size=512 \
    data.val_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=8192 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="$model_path" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size=64 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.max_model_len=8192 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    algorithm.use_kl_in_reward=False \
    reward_model.enable=False \
    reward_model.launch_reward_fn_async=True \
    custom_reward_function.path="$custom_reward_path" \
    custom_reward_function.name=compute_score \
    critic.optim.lr=1e-5 \
    critic.model.path=$model_path \
    critic.ppo_micro_batch_size_per_gpu=8 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name="$project_name" \
    trainer.experiment_name="$experiment_name" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=40 \
    trainer.test_freq=40 \
    trainer.total_epochs=3 \
    trainer.val_before_train=False \
    2>&1 | tee "$LOG_PATH"

echo "======================================================="
echo "Mixed training completed!"
echo "Check results in log file: $LOG_PATH"
