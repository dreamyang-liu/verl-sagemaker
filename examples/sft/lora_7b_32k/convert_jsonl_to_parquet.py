"""
Convert JSONL (messages format) to Parquet for verl SFT training.

Expected JSONL format (one JSON object per line):
    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]}
    {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

Usage:
    python convert_jsonl_to_parquet.py \
        --input /path/to/data.jsonl \
        --train_output /path/to/train.parquet \
        --val_output /path/to/val.parquet \
        --val_ratio 0.05
"""

import argparse
import json

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Convert JSONL (messages) to Parquet for verl SFT")
    parser.add_argument("--input", type=str, required=True, help="Path to input JSONL file")
    parser.add_argument("--train_output", type=str, required=True, help="Path to output train parquet file")
    parser.add_argument("--val_output", type=str, default=None, help="Path to output val parquet file (optional)")
    parser.add_argument("--val_ratio", type=float, default=0.05, help="Validation split ratio (default: 0.05)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    args = parser.parse_args()

    # Read JSONL
    records = []
    with open(args.input, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "messages" not in obj:
                raise ValueError(f"Line {i}: missing 'messages' key. Got keys: {list(obj.keys())}")
            messages = obj["messages"]
            # Basic validation
            for msg in messages:
                if "role" not in msg or "content" not in msg:
                    raise ValueError(f"Line {i}: each message must have 'role' and 'content'. Got: {msg}")
            records.append({"messages": messages})

    print(f"Loaded {len(records)} samples from {args.input}")

    df = pd.DataFrame(records)

    # Split train/val
    if args.val_output:
        df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        val_size = max(1, int(len(df) * args.val_ratio))
        val_df = df.iloc[:val_size]
        train_df = df.iloc[val_size:]
        print(f"Train: {len(train_df)}, Val: {len(val_df)}")
        train_df.to_parquet(args.train_output)
        val_df.to_parquet(args.val_output)
        print(f"Saved train to {args.train_output}")
        print(f"Saved val to {args.val_output}")
    else:
        df.to_parquet(args.train_output)
        print(f"Saved all data to {args.train_output}")


if __name__ == "__main__":
    main()
