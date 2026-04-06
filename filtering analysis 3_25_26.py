#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 24 12:01:33 2026

@author: justgrad
"""

import pandas as pd
import numpy as np

def log_step(df, step_name):
    print(f"\n--- {step_name} ---")
    print(f"Trials: {len(df)}")
    print(f"Participants: {df['UserId'].nunique()}")
    print(f"FlashIds: {df['FlashId'].nunique()}")
    return df

def assign_bins_centered(df, bin_column='Binomial Z', num_bins=9):
    """
    Assigns centered quantile-based bins into a 'bins' column, mimicking assign_bins().
    
    Bins are centered around 0: e.g., bin_-4 to bin_0 to bin_4 for num_bins=9.
    
    Parameters:
        df (pd.DataFrame): Input DataFrame
        bin_column (str): Column to base binning on
        num_bins (int): Must be odd (e.g., 9)
        
    Returns:
        df_binned (pd.DataFrame): DataFrame with 'bins' column added
    """
    assert num_bins % 2 == 1, "num_bins must be odd for centered binning"

    df = df.copy()

    num_side_bins = num_bins // 2
    df_neg = df[df[bin_column] < 0].sort_values(bin_column, ascending=False).copy()
    df_zero = df[df[bin_column] == 0].copy()
    df_pos = df[df[bin_column] > 0].sort_values(bin_column).copy()

    # Bin sizes
    neg_bin_size = len(df_neg) // num_side_bins
    pos_bin_size = len(df_pos) // num_side_bins

    # Labels
    neg_labels = [-(i+1) for i in range(num_side_bins)]
    pos_labels = [(i+1) for i in range(num_side_bins)]

    # Assign bins (negatives)
    neg_bins = np.repeat(neg_labels, neg_bin_size)
    neg_bins = np.append(neg_bins, [neg_labels[-1]] * (len(df_neg) - len(neg_bins)))
    df_neg["bins"] = neg_bins

    # Assign bins (positives)
    pos_bins = np.repeat(pos_labels, pos_bin_size)
    pos_bins = np.append(pos_bins, [pos_labels[-1]] * (len(df_pos) - len(pos_bins)))
    df_pos["bins"] = pos_bins

    # Center bin
    df_zero["bins"] = 0

    # Combine all
    df_binned = pd.concat([df_neg, df_zero, df_pos]).sort_index()
    df_binned["bins"] = pd.Categorical(df_binned["bins"])  # Optional: for modeling/grouping

    return df_binned

def debug_pipeline(df,
                   tier=1,
                   day=1,
                   min_rt=0.250,
                   max_rt=1.5,
                   min_correct=8,
                   num_bins=9):

    # -------------------------
    # STEP 0: raw
    # -------------------------
    log_step(df, "RAW DATA")

    # -------------------------
    # STEP 1: Tier + Day filter
    # -------------------------
    df = df[(df['Tier'] == tier) & (df['Day'] == day)].copy()
    log_step(df, "After Tier/Day filter")

    # -------------------------
    # STEP 2: First FlashId per user
    # -------------------------
    min_flash = df.groupby('UserId')['FlashId'].transform('min')
    df = df[df['FlashId'] == min_flash]
    log_step(df, "After first FlashId filter")

    # sanity check
    print("FlashIds per user (should be 1):")
    print(df.groupby('UserId')['FlashId'].nunique().value_counts())

    # -------------------------
    # STEP 3: RT filter
    # -------------------------
    before = len(df)
    df = df[(df['TotalRT'] >= min_rt) & (df['TotalRT'] <= max_rt)]
    after = len(df)

    print(f"\nRT filter removed {before - after} trials")
    log_step(df, "After RT filter")

    # -------------------------
    # STEP 4: Min correct per FlashId
    # -------------------------
    correct_counts = df.groupby('FlashId')['IsCorrect'].sum()

    print("\nCorrect trials per FlashId (distribution):")
    print(correct_counts.describe())

    valid_flashids = correct_counts[correct_counts >= min_correct].index

    before = df['FlashId'].nunique()
    df = df[df['FlashId'].isin(valid_flashids)]
    after = df['FlashId'].nunique()

    print(f"\nRemoved {before - after} FlashIds for min_correct")
    log_step(df, "After min_correct filter")

    # -------------------------
    # STEP 5: BINNING
    # -------------------------
    df = assign_bins_centered(df, num_bins=num_bins)

    print("\n--- BIN COUNTS ---")

    bin_summary = (
        df.groupby(['bins', 'IsIllegal'], observed=False)
        .agg(
            trials=('UserId', 'count'),
            participants=('UserId', 'nunique')
        )
        .reset_index()
        .sort_values(['bins', 'IsIllegal'])
    )
    
    print("\n--- BIN COUNTS (split by condition) ---")
    print(bin_summary)

    # -------------------------
    # EXTRA DIAGNOSTICS
    # -------------------------

    print("\nParticipants appearing in multiple bins:")
    multi_bin = df.groupby('UserId')['bins'].nunique()
    print(multi_bin.value_counts())

    print("\nTrials per participant (post-cleaning):")
    print(df.groupby('UserId').size().describe())

    return df, bin_summary

if __name__ == "__main__":
    df = pd.read_csv("/Users/justgrad/Library/CloudStorage/OneDrive-TheGeorgeWashingtonUniversity/Research/flash challenge/Flash Similarity Project/Flash Similarity data/Sandbox DDM 5 percent Binomial Z V2_5.csv", low_memory=False)

    cleaned_df, bin_summary = debug_pipeline(df)