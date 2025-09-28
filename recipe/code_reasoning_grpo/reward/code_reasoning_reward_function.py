#!/usr/bin/env python3
"""
Code Reasoning Reward Function for GRPO Training

This module provides reward computation for code reasoning tasks where the model
needs to predict the output of given code with specific inputs.

Key Features:
- Only extracts content from the last \boxed{} format
- Binary reward based on exact matching after normalization
- Numeric equivalence handling (1.0 == 1)
- Compatible with verl framework expectations
"""

import json
import re
import logging
from typing import Dict, Any, Optional

from verl.utils.reward_score.livecodebench.compute_score import compute_score as lcb_compute_score

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_boxed_content(text: str) -> Optional[str]:
    """
    Extract content from the LAST \boxed{} format only.
    
    Args:
        text (str): Text potentially containing \boxed{content}
        
    Returns:
        Optional[str]: Extracted content from the last \boxed{} or None if not found
    """
    if not text:
        return None
        
    # Pattern to match \boxed{content} with nested braces support
    patterns = [
        r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}',  # Handles nested braces
        r'\\boxed\{([^}]+)\}',  # Simple pattern fallback
        r'boxed\{([^}]+)\}',    # Without leading backslash
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            # Return the LAST match (most recent \boxed{})
            return matches[-1].strip()
    
    return None


def normalize_for_comparison(text: str) -> str:
    """
    Normalize text for comparison - handle numeric equivalence and newlines.
    
    Args:
        text (str): Text to normalize
        
    Returns:
        str: Normalized text
    """
    if not text:
        return ""
    
    text = text.strip()
    
    # Normalize escaped newlines to actual newlines for comparison
    text = text.replace('\\n', '\n')
    
    # Try to normalize as number with improved detection
    try:
        import re
        # Use regex to detect valid numeric formats
        # Matches: integers, floats, negative numbers, scientific notation
        numeric_pattern = r'^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$'
        
        if re.match(numeric_pattern, text):
            num = float(text)
            # If it's a whole number, convert to int string
            if num.is_integer():
                return str(int(num))
            else:
                # Use consistent formatting to avoid floating point precision issues
                return f"{num:.10g}"  # Removes trailing zeros and uses scientific notation when needed
    except (ValueError, AttributeError, OverflowError):
        pass
    
    return text


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info: Dict[str, Any] = None, **kwargs) -> float:
    """
    Compute reward score with data_source-based routing - verl framework compatible.
    
    This function routes to the appropriate scoring method based on data_source:
    - code_reasoning: Uses \boxed{} extraction and exact matching
    - codecontests, apps, taco, codeforces: Uses default verl reward scoring (code execution)
    
    Args:
        data_source: Source of the data (e.g., 'code_reasoning', 'codecontests')
        solution_str: The model's generated response
        ground_truth: Ground truth information (JSON string)
        extra_info: Additional information
        
    Returns:
        float: Reward score (1.0 for correct, 0.0 for incorrect)
    """
    if extra_info is None:
        extra_info = {}
        
    # # Route based on data source
    if "code_reasoning" in data_source or "code_execution" in data_source:
        # Use our custom code reasoning logic with \boxed{} extraction
        return compute_code_reasoning_score(data_source, solution_str, ground_truth, extra_info)
    else:
        # 调用livecodebench的compute_score，返回值是(score, metadata)
        score, _  = lcb_compute_score(
            completion=solution_str,
            test_cases=ground_truth,
            is_binary_reward=True,
            is_power4_reward=False
        )

        return float(score) if score is not False else 0.0
        

def compute_code_reasoning_score(data_source: str, solution_str: str, ground_truth: str, extra_info: Dict[str, Any] = None) -> float:
    """
    Compute reward score specifically for code reasoning tasks using \boxed{} extraction.
    
    Args:
        data_source: Source of the data (should contain 'code_reasoning')
        solution_str: The model's generated response
        ground_truth: Ground truth information (JSON string)
        extra_info: Additional information
        
    Returns:
        float: Reward score (1.0 for correct, 0.0 for incorrect)
    """
    if extra_info is None:
        extra_info = {}
        
    try:
        logger.debug(f"Computing code reasoning reward for data_source: {data_source}")
        logger.debug(f"Solution length: {len(solution_str)}")
        logger.debug(f"Ground truth: {str(ground_truth)[:100]}...")
        
        # Parse ground truth
        if isinstance(ground_truth, str):
            try:
                gt_data = json.loads(ground_truth)
            except json.JSONDecodeError:
                # If it's not JSON, treat it as direct expected output
                gt_data = {'expected_output': ground_truth}
        else:
            gt_data = ground_truth

        expected_output = gt_data.get('expected_output', '')
        test_input = gt_data.get('input', '')
        
        logger.debug(f"Expected output: {repr(expected_output)}")
        logger.debug(f"Test input: {repr(test_input)}")
        
        # Extract predicted output from solution - ONLY from \boxed{}
        predicted_output = extract_boxed_content(solution_str)
        
        if predicted_output is None:
            logger.warning(f"No \\boxed{{}} content found in code reasoning solution: {solution_str[:100]}...")
            return 0.0
            
        # Normalize both for comparison (mainly for numeric equivalence like 1.0 == 1)
        normalized_predicted = normalize_for_comparison(predicted_output)
        normalized_expected = normalize_for_comparison(expected_output)
        
        # Check if they match after normalization
        is_correct = normalized_predicted == normalized_expected
        score = 1.0 if is_correct else 0.0
        
        logger.info(f"Code reasoning score: {score} ({'CORRECT' if is_correct else 'INCORRECT'})")
        logger.info(f"Predicted: {repr(predicted_output)} -> normalized: {repr(normalized_predicted)}")
        logger.info(f"Expected: {repr(expected_output)} -> normalized: {repr(normalized_expected)}")
        
        return score
        
    except Exception as e:
        logger.error(f"Error in compute_code_reasoning_score: {e}")
        logger.error(f"Ground truth: {repr(ground_truth)}")
        logger.error(f"Solution: {solution_str[:200]}...")
        return 0.0


def compute_code_reasoning_reward(data_source: str, solution_str: str, ground_truth: str, extra_info: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Backward compatibility function that returns detailed results for code reasoning tasks.
    
    Args:
        data_source: Source of the data (e.g., 'code_reasoning')
        solution_str: The model's generated response
        ground_truth: Ground truth information (JSON string)
        extra_info: Additional information
        
    Returns:
        Dict: Detailed reward results including score and metadata
    """
    score = compute_code_reasoning_score(data_source, solution_str, ground_truth, extra_info)
    
    return {
        'score': score,
        'data_source': data_source,
        'metadata': {
            'solution_length': len(solution_str),
            'ground_truth_type': type(ground_truth).__name__,
            'extra_info': extra_info or {}
        }
    }
