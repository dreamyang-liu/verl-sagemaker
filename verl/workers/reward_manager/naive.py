from collections import defaultdict
from typing import Any, Optional, Dict, List, Tuple
import json
import os
import sys
import importlib.util
import multiprocessing

import torch
import ray
import cloudpickle  # for robust function shipping


from tqdm import tqdm
from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


# ---------- Ray worker ----------

@ray.remote
class _ScoreActor:
    """
    Long-lived actor that holds a serialized compute_score callable to avoid re-pickling each call.
    The callable must accept kwargs: data_source, solution_str, ground_truth, extra_info.
    """
    def __init__(self, compute_score_bytes: bytes):
        self._compute_score = cloudpickle.loads(compute_score_bytes)

    def score(self, data_source: str, solution_str: str, ground_truth: Any, extra_info: dict) -> Any:
        return self._compute_score(
            data_source=data_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
        )


@register("naive")  # keep same name; behavior is identical unless use_ray=True
class NaiveRewardManager(AbstractRewardManager):
    """The reward manager (now optionally Ray-parallel for compute_score)."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key: str = "data_source",
        # ---- new optional Ray knobs ----
        use_ray: bool = True,
        ray_pool_size: int = 64,
        ray_num_cpus: float = 1.0,
        ray_num_gpus: float = 0.0,
        ray_max_in_flight: Optional[int] = None,
    ) -> None:
        """
        Args (existing):
          tokenizer, num_examine, compute_score, reward_fn_key (unchanged)

        New (optional):
          use_ray: parallelize per-item compute_score with Ray actors
          ray_pool_size: number of actors
          ray_num_cpus / ray_num_gpus: resources reserved per actor
          ray_max_in_flight: cap outstanding Ray calls per __call__; defaults to len(batch)
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key

        # Ray options
        self.use_ray = use_ray
        self.ray_pool_size = ray_pool_size
        self.ray_num_cpus = ray_num_cpus
        self.ray_num_gpus = ray_num_gpus
        self.ray_max_in_flight = ray_max_in_flight

        # Build pool lazily on first use to avoid initializing Ray if not needed
        self._actors: List = []
        self._rr_idx: int = 0
        self._pool_built: bool = False

    # ---------- internal helpers ----------

    def _ensure_pool(self):
        if self._pool_built or not self.use_ray:
            return
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)
        fn_bytes = cloudpickle.dumps(self.compute_score)
        opts = {}
        if self.ray_num_cpus is not None:
            opts["num_cpus"] = self.ray_num_cpus
        if self.ray_num_gpus and self.ray_num_gpus > 0:
            opts["num_gpus"] = self.ray_num_gpus
        self._actors = [
            _ScoreActor.options(**opts).remote(fn_bytes) for _ in range(self.ray_pool_size)
        ]
        self._pool_built = True

    def _rr_submit(self, payload: Tuple[str, str, Any, dict]):
        data_source, solution_str, ground_truth, extra_info = payload
        h = self._actors[self._rr_idx].score.remote(data_source, solution_str, ground_truth, extra_info)
        self._rr_idx = (self._rr_idx + 1) % len(self._actors)
        return h

    # ---------- main API ----------

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """Same signature/behavior; if use_ray=True, only compute_score is parallelized."""
        # Shortcut: precomputed RM scores
        if "rm_scores" in data.batch.keys():
            return {"reward_tensor": data.batch["rm_scores"]} if return_dict else data.batch["rm_scores"]

        # Build Ray pool if requested
        self._ensure_pool()

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        already_print_data_sources: Dict[str, int] = {}

        # Prepare per-item payloads (do decoding locally; it's cheap and avoids shipping token tensors)
        payloads: List[Tuple[str, str, Any, dict]] = []
        idx_and_lengths: List[Tuple[int, int]] = []

        for i in range(len(data)):
            item = data[i]
            prompt_ids = item.batch["prompts"]
            prompt_len = prompt_ids.shape[-1]
            attn = item.batch["attention_mask"]

            valid_prompt_len = int(attn[:prompt_len].sum().item()) if hasattr(attn[:prompt_len].sum(), "item") else int(attn[:prompt_len].sum())
            valid_prompt_ids = prompt_ids[-valid_prompt_len:]

            response_ids = item.batch["responses"]
            valid_resp_len = int(attn[prompt_len:].sum().item()) if hasattr(attn[prompt_len:].sum(), "item") else int(attn[prompt_len:].sum())
            valid_resp_ids = response_ids[:valid_resp_len]

            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_resp_ids, skip_special_tokens=True)

            gt = item.non_tensor_batch["reward_model"]["ground_truth"]
            if isinstance(gt, str):
                gt = json.loads(gt)

            data_source = item.non_tensor_batch[self.reward_fn_key]
            extra_info = dict(item.non_tensor_batch.get("extra_info", {}))
            num_turns = item.non_tensor_batch.get("__num_turns__", None)
            extra_info["num_turns"] = num_turns

            payloads.append((data_source, response_str, gt, extra_info))
            idx_and_lengths.append((i, valid_resp_len))

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

        inflight_cap = self.ray_max_in_flight or len(payloads)
        # Submit with simple back-pressure
        in_flight: List[ray.ObjectRef] = []
        order_refs: List[ray.ObjectRef] = []

        total = len(payloads)
        submitted = 0
        completed = 0

        use_pbar = (tqdm is not None)  # toggle if you want a flag, e.g., self.use_progressbar
        pbar = tqdm(total=total, desc="compute_score (Ray)", leave=False) if use_pbar else None
        log_every = max(1, total // 20)  # ~5% granularity for logs if no tqdm

        for p in payloads:
            # back-pressure: wait if we hit the cap
            if len(in_flight) >= inflight_cap:
                ready, in_flight = ray.wait(in_flight, num_returns=1)
                completed += len(ready)
                if pbar:
                    pbar.update(len(ready))
                else:
                    if (submitted + completed) % log_every == 0:
                        logger.info(f"[reward] progress: submitted={submitted}/{total}, completed={completed}")

            ref = self._rr_submit(p)
            in_flight.append(ref)
            order_refs.append(ref)
            submitted += 1

        # Final drain so progress reaches 100%
        while in_flight:
            # drain a few at a time for smoother progress updates
            num = min(32, len(in_flight))
            ready, in_flight = ray.wait(in_flight, num_returns=num)
            completed += len(ready)
            if pbar:
                pbar.update(len(ready))
            else:
                if (submitted + completed) % log_every == 0 or not in_flight:
                    logger.info(f"[reward] progress: submitted={submitted}/{total}, completed={completed}")

        if pbar:
            pbar.close()

        scores = ray.get(order_refs)

        # Write back results and extras
        for (i, valid_resp_len), score in zip(idx_and_lengths, scores):
            if isinstance(score, dict):
                reward = score["score"]
                for k, v in score.items():
                    reward_extra_info[k].append(v)
            else:
                reward = score
            if valid_resp_len > 0:
                reward_tensor[i, valid_resp_len - 1] = float(reward)

        # Optional debug prints (unchanged)
        # Note: we only print once per distinct data_source up to num_examine
        for (ds, sol, gt, _), (i, _) in zip(payloads, idx_and_lengths):
            if already_print_data_sources[ds] < self.num_examine:
                already_print_data_sources[ds] += 1
                # original code printed prompt as well; add if you like
                print("[response]", sol)
                print("[ground_truth]", gt)
                sc = scores[i] if i < len(scores) else None
                if isinstance(sc, dict):
                    for k, v in sc.items():
                        print(f"[{k}]", v)
                else:
                    print("[score]", sc)

        return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info} if return_dict else reward_tensor