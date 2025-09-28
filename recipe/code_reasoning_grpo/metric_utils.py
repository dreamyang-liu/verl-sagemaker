#!/usr/bin/env python3
"""
Custom metric utilities for Code Reasoning GRPO Training

This module provides metrics computation functions that separate code reasoning
and code generation tasks based on data_source field.
"""

from typing import Any, Dict
import numpy as np
import torch
from verl import DataProto
from verl.trainer.ppo.metric_utils import compute_data_metrics


def compute_data_metrics_by_source(batch: DataProto, use_critic: bool = True) -> Dict[str, Any]:
    """
    Computes metrics from a batch of data, with separate metrics for code reasoning and code generation tasks.

    This function calculates metrics separately for:
    1. Code generation tasks (non-code_reasoning) - using original metric names
    2. Code reasoning tasks - using train/code_reasoning/ prefix

    Args:
        batch: A DataProto object containing batch data with token-level scores, rewards, advantages, etc.
        use_critic: Whether to include critic-specific metrics. Defaults to True.

    Returns:
        A dictionary of metrics including:
            - Code generation metrics (critic/*, response_length/*, etc.) - only for non-code_reasoning data
            - Code reasoning metrics (train/code_reasoning/*) - only for code_reasoning data
    """
    # Get data_source information
    data_sources = batch.non_tensor_batch.get("data_source", None)
    if data_sources is None:
        # If no data_source info, fall back to overall metrics
        return compute_data_metrics(batch, use_critic)
    
    # Create masks for different task types
    code_reasoning_mask = np.array([("code_reasoning" in ds) for ds in data_sources])
    code_generation_mask = ~code_reasoning_mask  # All non-code_reasoning tasks
    
    metrics = {}
    
    # Compute code generation metrics (using original metric names)
    if code_generation_mask.any():
        cg_metrics = _compute_metrics_with_mask(batch, code_generation_mask, use_critic)
        # Use original metric names for code generation tasks
        metrics.update(cg_metrics)
    
    # Compute code reasoning metrics (using train/code_reasoning/ prefix)
    if code_reasoning_mask.any():
        cr_metrics = _compute_metrics_with_mask(batch, code_reasoning_mask, use_critic)
        # Add code reasoning metrics with prefix
        cr_prefixed_metrics = {f"train/code_reasoning/{k}": v for k, v in cr_metrics.items()}
        metrics.update(cr_prefixed_metrics)
    
    return metrics


def _compute_metrics_with_mask(batch: DataProto, mask: np.ndarray, use_critic: bool = True) -> Dict[str, Any]:
    """
    Computes metrics for a subset of the batch identified by the mask.

    Args:
        batch: A DataProto object containing batch data
        mask: Boolean mask to select subset of samples
        use_critic: Whether to include critic-specific metrics

    Returns:
        A dictionary of metrics for the masked subset
    """
    # Apply mask to get subset indices
    subset_indices = np.where(mask)[0]
    
    if len(subset_indices) == 0:
        return {}
    
    # Extract relevant tensors and apply mask
    sequence_score = batch.batch["token_level_scores"].sum(-1)[subset_indices]
    sequence_reward = batch.batch["token_level_rewards"].sum(-1)[subset_indices]
    
    advantages = batch.batch["advantages"][subset_indices]
    returns = batch.batch["returns"][subset_indices]
    
    max_response_length = batch.batch["responses"].shape[-1]
    prompt_mask = batch.batch["attention_mask"][:, :-max_response_length].bool()[subset_indices]
    response_mask = batch.batch["response_mask"].bool()[subset_indices]
    
    # Compute response and prompt lengths for subset
    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()
    
    max_prompt_length = prompt_mask.size(-1)
    
    # Get valid advantages and returns using response mask
    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)
    
    metrics = {
        # score
        "critic/score/mean": torch.mean(sequence_score).detach().item(),
        "critic/score/max": torch.max(sequence_score).detach().item(),
        "critic/score/min": torch.min(sequence_score).detach().item(),
        # reward
        "critic/rewards/mean": torch.mean(sequence_reward).detach().item(),
        "critic/rewards/max": torch.max(sequence_reward).detach().item(),
        "critic/rewards/min": torch.min(sequence_reward).detach().item(),
        # adv
        "critic/advantages/mean": torch.mean(valid_adv).detach().item(),
        "critic/advantages/max": torch.max(valid_adv).detach().item(),
        "critic/advantages/min": torch.min(valid_adv).detach().item(),
        # returns
        "critic/returns/mean": torch.mean(valid_returns).detach().item(),
        "critic/returns/max": torch.max(valid_returns).detach().item(),
        "critic/returns/min": torch.min(valid_returns).detach().item(),
        # response length
        "response_length/mean": torch.mean(response_length).detach().item(),
        "response_length/max": torch.max(response_length).detach().item(),
        "response_length/min": torch.min(response_length).detach().item(),
        "response_length/clip_ratio": torch.mean(torch.eq(response_length, max_response_length).float()).detach().item(),
        # prompt length
        "prompt_length/mean": torch.mean(prompt_length).detach().item(),
        "prompt_length/max": torch.max(prompt_length).detach().item(),
        "prompt_length/min": torch.min(prompt_length).detach().item(),
        "prompt_length/clip_ratio": torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }
    
    # Add critic-specific metrics if enabled
    if use_critic:
        values = batch.batch["values"][subset_indices]
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)
        
        critic_metrics = {
            # values
            "critic/values/mean": torch.mean(valid_values).detach().item(),
            "critic/values/max": torch.max(valid_values).detach().item(),
            "critic/values/min": torch.min(valid_values).detach().item(),
            # vf explained var
            "critic/vf_explained_var": (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
        }
        metrics.update(critic_metrics)
    
    # Handle multi-turn conversation metrics if present
    if "__num_turns__" in batch.non_tensor_batch:
        num_turns = batch.non_tensor_batch["__num_turns__"][subset_indices]
        metrics.update({
            "num_turns/min": num_turns.min(),
            "num_turns/max": num_turns.max(),
            "num_turns/mean": num_turns.mean(),
        })
    
    return metrics
