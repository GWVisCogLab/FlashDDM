#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HPC-Optimized Script for Adding Binomial Z to Sandbox 5% with RT & Choice Column

Updated: Feb 27, 2025

✅ Uses Multiprocessing for Faster Processing
✅ Computes TouchTime, SwipeTime, TotalRT, and Choice
✅ Converts IsCorrect from (-1,1) → (0,1)
✅ Saves Output to: /scratch/mitroffgrp/Justin/data/
✅ Reads Input From: /scratch/mitroffgrp/Justin/data/ASDB_flashchallenge_6-100_022625.csv
✅ Keeps & Renames Only Relevant Columns for Final Output

@author: justgrad
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import multiprocessing as mp
from datetime import datetime

# ✅ Define paths
input_csv = "/scratch/mitroffgrp/Justin/data/sandbox_5pct.csv"
output_csv = "/scratch/mitroffgrp/Justin/data/Sandbox_DDM_5_percent_Binomial_Z.csv"
log_file = "/scratch/mitroffgrp/Justin/data/binomial_z_log.txt"

# ✅ Start logging
start_time = datetime.now()
print(f"🚀 Script started at {start_time}")

# ✅ Read input CSV
if not os.path.exists(input_csv):
    raise FileNotFoundError(f"❌ Input file not found: {input_csv}")

data = pd.read_csv(input_csv)
print(f"✅ Loaded {len(data)} rows from {input_csv}")

# ✅ Assign sequential trial numbers within each SeqId group
data['trialnum'] = data.groupby('ChalengeId').cumcount() + 1
print("✅ Trial numbers assigned")

# ✅ Compute TouchTime, SwipeTime, and TotalRT
data['TouchTime'] = data['DragTime'] - data['WaitTime']
data['SwipeTime'] = data['ReleaseTime'] - data['DragTime']
data['TotalRT'] = data['SwipeTime'] + data['TouchTime']

data['TouchTime'] /= 1000
data['SwipeTime'] /= 1000
data['TotalRT'] /= 1000

print("✅ RT measures (TouchTime, SwipeTime, TotalRT) computed")

# ✅ Convert IsCorrect (-1, 1) → (0, 1)
data['IsCorrect'] = data['IsCorrect'].replace(-1, 0)

# ✅ Compute Choice: 
# - If IsCorrect == 1 → Choice = IsIllegal
# - If IsCorrect == 0 → Choice = Opposite of IsIllegal
data['Choice'] = np.where(data['IsCorrect'] == 1, data['IsIllegal'], 1 - data['IsIllegal'])
print("✅ Choice column computed")

# ✅ Function to calculate Binomial Z-score for a single group
def calculate_z_score(group):
    group = group.copy()

    # Shift IsIllegal to exclude current trial from prior evidence
    group['prior_illegal'] = group['IsIllegal'].shift().fillna(0)
    group['prior_cumulative'] = group['prior_illegal'].cumsum()

    # Trial number is 1-indexed, so prior_n is trialnum - 1
    group['prior_n'] = group['trialnum'] - 1
    group.loc[group['prior_n'] <= 0, 'prior_n'] = np.nan  # invalid for first trial

    # Proportion of prohibited before current trial
    group['proportion'] = group['prior_cumulative'] / group['prior_n']

    # Standard error
    group['std_error'] = np.sqrt(group['proportion'] * (1 - group['proportion']) / group['prior_n'])

    # Compute Binomial Z where valid
    valid_rows = group['std_error'].notna() & group['proportion'].between(0, 1, inclusive='neither')
    group.loc[valid_rows, 'Binomial Z'] = (group.loc[valid_rows, 'proportion'] - 0.5) / group.loc[valid_rows, 'std_error']

    return group


# ✅ Convert the DataFrame into a list of DataFrames (each group is processed separately)
seqid_groups = [group for _, group in data.groupby('ChalengeId', group_keys=False)]

# ✅ Dynamically determine number of parallel processes
total_mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9  # System memory in GB
memory_per_worker = 2  # Estimate ~2GB per worker
max_workers = max(1, int(total_mem_gb // memory_per_worker))

# ✅ Use minimum of CPU count and memory-based worker limit
cpu_count = min(mp.cpu_count() // 2, max_workers)
print(f"🚀 Parallel processing with {cpu_count} cores...")

# ✅ Multiprocessing: Apply function to each group in parallel
with mp.Pool(cpu_count) as pool:
    results = pool.map(calculate_z_score, seqid_groups)

# ✅ Combine processed groups back into a DataFrame
data_with_z_scores = pd.concat(results, ignore_index=True)

# ✅ Keep all rows; BinomialZ may be NaN for early trials
if 'Binomial Z' not in data_with_z_scores.columns:
    data_with_z_scores['Binomial Z'] = np.nan
else:
    data_with_z_scores['Binomial Z'] = data_with_z_scores['Binomial Z'].astype(float)


# ✅ Subset trials between 1 and 15
data_with_z_scores = data_with_z_scores[(data_with_z_scores['trialnum'] >= 1) & (data_with_z_scores['trialnum'] <= 15)]

# ✅ Keep only the minimum SeqId per UserId
min_seq_id_per_user = data_with_z_scores.groupby('UserId')['ChalengeId'].transform('min')
data_with_z_scores = data_with_z_scores[data_with_z_scores['ChalengeId'] == min_seq_id_per_user]

# ✅ Select & Rename Columns
columns_to_keep = {
    'ChalengeId': 'FlashId',
    'UserId': 'UserId',
    'Tier': 'Tier',
    'Day': 'Day',
    'IllegalItemProbability': 'IllegalItemProbability',
    'ItemId': 'ItemId',
    'IsIllegal': 'IsIllegal',
    'IsCorrect': 'IsCorrect',
    'sandboxId': 'SandboxId',
    'TouchTime': 'TouchTime',
    'SwipeTime': 'SwipeTime',
    'TotalRT': 'TotalRT',
    'Choice': 'Choice',
    'trialnum': 'TrialNum',
    'Binomial Z': 'BinomialZ'
}

# ✅ Keep only relevant columns & rename them
data_final = data_with_z_scores[list(columns_to_keep.keys())].rename(columns=columns_to_keep)

# ✅ Save final dataset
data_final.to_csv(output_csv, index=False)
print(f"✅ Final Output saved to {output_csv}")

# ✅ Histogram of Binomial Z Scores
plt.figure(figsize=(10, 6))
plt.hist(data_final['BinomialZ'], bins=40, color='blue', edgecolor='black')
plt.xlabel('Binomial Z Score')
plt.ylabel('Frequency')
plt.title('Histogram of Binomial Z Scores after Processing')
plt.grid(True)

# ✅ Save histogram to file
histogram_path = "/scratch/mitroffgrp/Justin/data/binomial_z_histogram.png"
plt.savefig(histogram_path, dpi=300)
print(f"📊 Histogram saved to {histogram_path}")

# ✅ Log completion time
end_time = datetime.now()
print(f"✅ Script completed at {end_time}, Duration: {end_time - start_time}")

# ✅ Save log file
with open(log_file, "a") as f:
    f.write(f"✅ Script run on {start_time}, completed in {end_time - start_time}\n")
