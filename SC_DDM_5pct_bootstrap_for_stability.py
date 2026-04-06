import os
import sys
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from multiprocessing import Pool, cpu_count
from pyddm import Model, Sample, fit_adjust_model, Fittable, LossRobustBIC
from pyddm.models import DriftConstant, BoundConstant, OverlayChain, OverlayNonDecision, ICPoint



# Define output directory setup
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
num_bins = 9
percent_sizes = [0.2,0.4,0.6,0.8,1]
num_bootstraps = 200
subsample_fraction = 0.9
output_dir_base = os.path.abspath(f"/scratch/mitroffgrp/Justin/outputs/DDM5pct_bootstrap_output_{num_bins}bins_{timestamp}")
os.makedirs(output_dir_base, exist_ok=True)

timestamp_file = "/scratch/mitroffgrp/Justin/outputs/latest_timestamp.txt"

# ✅ Save timestamp to a file
with open(timestamp_file, "w") as f:
    f.write(timestamp)

print(f"✅ Timestamp saved: {timestamp}")

# File paths
# param_csv_path = os.path.join(output_dir_base, f"ddm_params_{timestamp}.csv")
# descriptives_csv_path = os.path.join(output_dir_base, f"descriptives_{timestamp}.csv")
log_file_path = os.path.join(output_dir_base, f"log_output_new_filtering_{timestamp}.txt")
# fitting_time_csv_path = os.path.join(output_dir_base, f"fitting_times_{timestamp}.csv")  # NEW

# Set up logging to save to a file as well as the console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file_path, mode='w'),  # Overwrite log file on each run
        logging.StreamHandler(sys.stdout)  # Print logs to console
    ]
)
sys.stdout.flush()
sys.stderr.flush()



logger = logging.getLogger(__name__)



# Initialize CSV files
# with open(param_csv_path, "w") as f:
#     f.write("slice_id,bin_id,condition,type,drift,bound,nondectime, bias\n")
# logger.info(f"Parameter CSV initialized at: {param_csv_path}")

# with open(descriptives_csv_path, "w") as f:
#     f.write("slice_id,bin_id,mean_total_rt,std_total_rt,mean_touch_rt,std_touch_rt,mean_swipe_rt,std_swipe_rt,accuracy,mean_binomialZ,std_binomialZ,n_trials,n_prohibited,n_allowed\n")
# logger.info(f"Descriptives CSV initialized at: {descriptives_csv_path}")

logger.info(f"Log file initialized at: {log_file_path}")

# with open(fitting_time_csv_path, "w") as f:
#     f.write("slice_id,bin_id,fit_time_seconds\n")  # NEW
# logger.info(f"Fitting time CSV initialized at: {fitting_time_csv_path}")

# Store fitting times
fitting_times = []  # NEW: List to store fitting durations

# Function to save parameters
def save_params_to_csv(params, bin_id, condition, slice_id, fit_type, csv_path):
    with open(csv_path, "a") as f:
        f.write(f"{slice_id},{bin_id},{condition},{fit_type},{params['drift']},{params['bound']},{params['nondectime']},{params['bias']},{params['bic']}\n")


# Function to save descriptives
def save_descriptives_to_csv(slice_id, bin_id, df, csv_path):
    if df.empty:
        logger.warning(f"No data to save for slice {slice_id}, bin {bin_id}")
        return
    
    mean_total_rt = df["TotalRT"].mean()
    std_total_rt = df["TotalRT"].std()
    mean_touch_rt = df["TouchTime"].mean()
    std_touch_rt = df["TouchTime"].std()
    mean_swipe_rt = df["SwipeTime"].mean()
    std_swipe_rt = df["SwipeTime"].std()
    accuracy = df["IsCorrect"].mean()
    mean_binomialZ = df["BinomialZ"].mean()
    std_binomialZ = df["BinomialZ"].std()
    n_trials = len(df)  # Add total trial count per bin
    n_prohibited = len(df[df['IsIllegal'] == 1])
    n_allowed = len(df[df['IsIllegal'] == 0])


    with open(csv_path, "a") as f:
        f.write(f"{slice_id},{bin_id},{mean_total_rt},{std_total_rt},{mean_touch_rt},{std_touch_rt},{mean_swipe_rt},{std_swipe_rt},{accuracy},{mean_binomialZ},{std_binomialZ},{n_trials},{n_prohibited},{n_allowed}\n")
        
    logger.info(f"Descriptives saved for slice {slice_id}, bin {bin_id} (N={n_trials})")


# Function to assign bins based on 'Binomial Z'
def assign_bins(df, bin_column='BinomialZ', num_bins=9):
    bins = pd.qcut(df[bin_column], q=num_bins, labels=False, duplicates='drop')
    df["bins"] = bins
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
    df_neg = df[df[bin_column] < 0].sort_values(bin_column, ascending=False)
    df_zero = df[df[bin_column] == 0]
    df_pos = df[df[bin_column] > 0].sort_values(bin_column)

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

def bootstrap_worker(args):

    bin_id, pct, bootstrap_id, bin_data = args

    results = []

    pool_size = int(len(bin_data) * pct)

    # if pool_size < 50:
    #     return results

    pool = bin_data.sample(n=pool_size, replace=False)

    sample = pool.sample(frac=subsample_fraction)
    
    

    conditions = {
        "prohibited": sample[sample["IsIllegal"] == 1],
        "allowed": sample[sample["IsIllegal"] == 0]
    }

    for condition, condition_data in conditions.items():

        # if len(condition_data) < 20:
        #     continue
        
        participants = condition_data['UserId'].nunique()
        trials = len(condition_data)

        fit, fit_time = fit_ddm_single(
            condition_data,
            "TotalRT",
            "IsCorrect"
        )

        results.append({
            "bin": bin_id,
            "data_percent": pct,
            "bootstrap": bootstrap_id,
            "condition": condition,
            **fit,
            "fit_time": fit_time, 
            "participants": participants,
            "trials": trials
        })

    return results

def run_bin_stability_bootstrap(df):

    bins = np.unique(df["bins"].dropna())
    bin_dfs = {b: df[df["bins"] == b] for b in bins}

    tasks = []
    
    for bin_id in bins:
        bin_df = bin_dfs[bin_id]
        for pct in percent_sizes:
            for b in range(num_bootstraps):
                tasks.append((bin_id, pct, b, bin_df))

    logger.info(f"Total bootstrap jobs: {len(tasks)}")

    results = []

    with Pool(cpu_count()) as pool:

        for r in pool.imap_unordered(bootstrap_worker, tasks):
            results.extend(r)
    
    results_df = pd.DataFrame(results)
    
    numeric_cols = [
        "drift","bound","nondectime","bias",
        "bic","fit_time","participants","trials"
    ]
    
    results_df[numeric_cols] = results_df[numeric_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    return results_df

def compute_stability(df):

    summary = df.groupby(
        ["bin","data_percent","condition"]
    ).agg(

        drift_mean=("drift","mean"),
        drift_se=("drift","sem"),

        bound_mean=("bound","mean"),
        bound_se=("bound","sem"),

        ndt_mean=("nondectime","mean"),
        ndt_se=("nondectime","sem"),

        bias_mean=("bias","mean"),
        bias_se=("bias","sem"),

        bic_mean=("bic","mean"),
        bic_se=("bic","sem"),
        
        participants_mean=("participants", "mean"),
        participants_se=("participants","sem"),
        
        trials_mean=("trials", "mean"),
        trials_se=("trials","sem"),

    ).reset_index()

    return summary

# Function to fit a single DDM model and return parameters
import time

def fit_ddm_single(data, rt_column, choice_column):
    start_time = time.time()  # NEW: Track fitting start time
    sample = Sample.from_pandas_dataframe(data, rt_column_name=rt_column, choice_column_name=choice_column)

    model = Model(
        name="DDM Model",
        drift=DriftConstant(drift=Fittable(minval=-10, maxval=10)),
        bound=BoundConstant(B=Fittable(minval=0.5, maxval=5)),
        overlay=OverlayChain(overlays=[OverlayNonDecision(nondectime=Fittable(minval=0, maxval=3))]),
        IC=ICPoint(x0=Fittable(minval=-0.5, maxval=0.5)),
        dx=0.01, dt=0.01, T_dur=5
    )

    # Suppress logging during fitting
    logging.disable(logging.CRITICAL)
    try:
        fit_model = fit_adjust_model(model=model, sample=sample, lossfunction=LossRobustBIC)
    except Exception as e:
        logger.error(f"Error during DDM fitting: {e}")
        return {
            "drift": np.nan,
            "bound": np.nan,
            "nondectime": np.nan,
            "bias": np.nan,
            "bic": np.nan
        }, np.nan
    finally:
        logging.disable(logging.NOTSET)

        
    loss = fit_model.fitresult.value()
    end_time = time.time()  # NEW: Track fitting end time
    fit_time = end_time - start_time  # NEW: Compute duration

    return {
        "drift": float(fit_model.get_dependence("drift").drift),
        "bound": float(fit_model.get_dependence("bound").B),
        "nondectime": float(fit_model.get_dependence("overlay").nondectime),
        "bias": float(fit_model.get_dependence("IC").x0),
        "bic": float(loss)
    }, fit_time




def subset_first_flashid_with_correct_trials_and_rt_ddm_new(
    df,
    user_col='UserId',
    flashid_col='FlashId',
    tier=1,
    day=1,
    correct_col='IsCorrect',
    rt_col='TotalRT',
    min_rt=0.250,
    max_rt=1.5,
    min_correct=8
):
    # Step 1: filter Tier & Day
    subset_df = df[(df['Tier'] == tier) & (df['Day'] == day)].copy()

    # Step 2: get min FlashId per user
    min_flashid_per_user = subset_df.groupby(user_col)[flashid_col].transform('min')

    # ✅ FIXED LINE
    subset_df = subset_df[subset_df[flashid_col] == min_flashid_per_user]

    # Step 3: RT filtering
    subset_df = subset_df[
        (subset_df[rt_col] >= min_rt) &
        (subset_df[rt_col] <= max_rt)
    ]

    # Step 4: enforce minimum correct trials per FlashId
    correct_counts = subset_df.groupby(flashid_col)[correct_col].sum()
    valid_flashids = correct_counts[correct_counts >= min_correct].index

    subset_df = subset_df[subset_df[flashid_col].isin(valid_flashids)]

    # Logging
    logger.info(
        f"NEW DDM FINAL: Trials = {len(subset_df)}, "
        f"Flash Challenges = {subset_df[flashid_col].nunique()}, "
        f"Participants = {subset_df[user_col].nunique()}"
    )

    return subset_df



# Main execution
if __name__ == "__main__":
    df = pd.read_csv("/scratch/mitroffgrp/Justin/data/Sandbox DDM 5 percent Binomial Z V2_5.csv", low_memory=False)
    df = subset_first_flashid_with_correct_trials_and_rt_ddm_new(df)
    
    df = assign_bins_centered(df)
    
    # Print counts of sandboxId and log them
    sandbox_counts = df["sandboxId"].value_counts()
    logger.info("Counts of SandboxId values:\n" + str(sandbox_counts))

    logger.info("Starting bin-level bootstrap stability analysis")

    bootstrap_results = run_bin_stability_bootstrap(df)
    
    print(bootstrap_results.dtypes)
    
    summary = compute_stability(bootstrap_results)
    
    bootstrap_results.to_csv(
        os.path.join(output_dir_base,f"bootstrap_bin_fit_metrics_new_filtering_{timestamp}.csv"),
        index=False
    )
    
    summary.to_csv(
        os.path.join(output_dir_base,f"bootstrap_bin_stability_summary_new_filtering_{timestamp}.csv"),
        index=False
    )

    # logger.info(f"Processing complete. Results saved to {param_csv_path} and {descriptives_csv_path}.")
    logger.info(f"Full log saved at {log_file_path}.")

