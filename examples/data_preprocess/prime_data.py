import os
import pandas as pd
from datasets import load_dataset
from pathlib import Path

# Define the paths
home_dir = os.path.expanduser("~")
output_dir = os.path.join(home_dir, "data", "code")

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)
# Download the dataset
dataset = load_dataset("PRIME-RL/Eurus-2-RL-Data")

# Process train and test splits in the dataset
for split in ['train', 'validation']:
    if split in dataset:
        df = dataset[split]
        # Filter entries where ability is 'code'
        df = df.filter(lambda example: example['ability'] == 'code')
        
        output_path = os.path.join(output_dir, f"{split}.parquet")
        df.to_parquet(output_path)

data = pd.read_parquet(os.path.join(output_dir, f"train.parquet"))
