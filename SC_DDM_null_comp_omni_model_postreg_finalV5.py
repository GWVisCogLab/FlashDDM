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
num_scrambles = 1000  # Number of scrambled fits per slice
num_slices = 19  # New: 19 independent slices based on sandboxId
output_dir_base = os.path.abspath(f"/scratch/mitroffgrp/Justin/outputs/DDMFinal_output_{num_bins}bins_{timestamp}")
os.makedirs(output_dir_base, exist_ok=True)

timestamp_file = "/scratch/mitroffgrp/Justin/outputs/latest_timestamp.txt"

# ✅ Save timestamp to a file
with open(timestamp_file, "w") as f:
    f.write(timestamp)

print(f"✅ Timestamp saved: {timestamp}")

# File paths
param_csv_path = os.path.join(output_dir_base, f"ddm_params_{timestamp}.csv")
descriptives_csv_path = os.path.join(output_dir_base, f"descriptives_{timestamp}.csv")
log_file_path = os.path.join(output_dir_base, f"log_output_{timestamp}.txt")
fitting_time_csv_path = os.path.join(output_dir_base, f"fitting_times_{timestamp}.csv")  # NEW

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
with open(param_csv_path, "w") as f:
    f.write("slice_id,bin_id,condition,type,drift,bound,nondectime, bias\n")
logger.info(f"Parameter CSV initialized at: {param_csv_path}")

with open(descriptives_csv_path, "w") as f:
    f.write("slice_id,bin_id,mean_total_rt,std_total_rt,mean_touch_rt,std_touch_rt,mean_swipe_rt,std_swipe_rt,accuracy,mean_binomialZ,std_binomialZ,n_trials,n_prohibited,n_allowed\n")
logger.info(f"Descriptives CSV initialized at: {descriptives_csv_path}")

logger.info(f"Log file initialized at: {log_file_path}")

with open(fitting_time_csv_path, "w") as f:
    f.write("slice_id,bin_id,fit_time_seconds\n")  # NEW
logger.info(f"Fitting time CSV initialized at: {fitting_time_csv_path}")

# Store fitting times
fitting_times = []  # NEW: List to store fitting durations

# Function to save parameters
def save_params_to_csv(params, bin_id, condition, slice_id, fit_type, csv_path):
    with open(csv_path, "a") as f:
        f.write(f"{slice_id},{bin_id},{condition},{fit_type},{params['drift']},{params['bound']},{params['nondectime']},{params['bias']}\n")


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



# Function to assign slices based on `sandboxId`
def assign_slices(df, num_slices):
    min_id, max_id = df["SandboxId"].min(), df["SandboxId"].max()
    
    # Create slice edges from min to max sandboxId
    slice_edges = np.linspace(min_id, max_id, num_slices + 1, endpoint=True)
    
    # Assign each sandboxId to a slice based on the edges
    df["slice_id"] = np.digitize(df["SandboxId"], slice_edges, right=False) - 1
    
    df["slice_id"] = df["slice_id"].clip(0, num_slices - 1)
    
    return df



# Function to assign bins based on 'Binomial Z'
def assign_bins(df, bin_column='Binomial Z', num_bins=9):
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
    finally:
        logging.disable(logging.NOTSET)

        
    end_time = time.time()  # NEW: Track fitting end time
    fit_time = end_time - start_time  # NEW: Compute duration
    fitting_times.append(fit_time)  # NEW: Store fitting duration

    return {
        "drift": fit_model.get_dependence("drift").drift,
        "bound": fit_model.get_dependence("bound").B,
        "nondectime": fit_model.get_dependence("overlay").nondectime,
        "bias": fit_model.get_dependence("IC").x0

    }, fit_time  # Return parameters and fitting time



# Function to scramble bins within each slice
def scramble_bins_within_slice(df, random_seed=None):
    if random_seed is not None:
        np.random.seed(random_seed)
    df["bins"] = np.random.permutation(df["bins"].values)  # In-place modification
    return df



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

def fit_models_for_bin_slice_wrapper(args):
    return fit_models_for_bin_slice(*args)


# Function to fit models for actual and scrambled data
def fit_models_for_bin_slice(slice_id, bin_id, df, rt_column, csv_path, descriptives_path, is_scrambled=False, scramble_id=None):
    """ Fits models for actual or scrambled data in parallel. """
    
    slice_data = df[df["slice_id"] == slice_id]
    
    # If scrambling, shuffle bin assignments
    if is_scrambled:
        slice_data = scramble_bins_within_slice(slice_data)
    
    bin_data = slice_data[slice_data["bins"] == bin_id]
    
    if bin_data.empty:
        logger.warning(f"Skipping slice {slice_id}, bin {bin_id} (scrambled: {is_scrambled}, iteration: {scramble_id}) due to empty data.")
        return []
    
    fitting_times_local = []  # Store fit times for this process
    
    if not is_scrambled:  
        # Save descriptives for actual data (not needed for scrambled)
        save_descriptives_to_csv(slice_id, bin_id, bin_data, descriptives_path)

    # Fit both conditions
    conditions = {
        "prohibited": bin_data[bin_data["IsIllegal"] == 1],
        "allowed": bin_data[bin_data["IsIllegal"] == 0]
    }

    for condition, condition_data in conditions.items():
        if condition_data.empty:
            continue

        fitted_params, fit_time = fit_ddm_single(condition_data, rt_column, "IsCorrect")
        fit_type = "scrambled" if is_scrambled else "actual"
        save_params_to_csv(fitted_params, bin_id, condition, slice_id, fit_type, csv_path)
        
        fitting_times_local.append(fit_time)

    return fitting_times_local  # Return times for aggregation

# Parallel execution
def parallel_fitting(df, rt_column, num_scrambles):
    """ Runs both actual and scrambled fits in parallel. """
    
    bins = np.unique(df["bins"].dropna())
    global fitting_times  # Ensure it's updated globally
    fitting_times = []
    
    # Generate task list for actual fits
    actual_tasks = [
        (slice_id, bin_id, df, rt_column, param_csv_path, descriptives_csv_path, False, None)
        for slice_id in range(num_slices)
        for bin_id in bins
    ]
    
    # Generate task list for scrambled fits
    scrambled_tasks = [
        (slice_id, bin_id, df, rt_column, param_csv_path, descriptives_csv_path, True, scramble_id)
        for slice_id in range(num_slices)
        for bin_id in bins
        for scramble_id in range(num_scrambles)
    ]

    tasks = actual_tasks + scrambled_tasks  # Combine actual & scrambled tasks
    total_tasks = len(tasks)

    start_time = time.time()
    completed_tasks = 0

    def log_progress(_):
        nonlocal completed_tasks
        completed_tasks += 1
        elapsed_time = time.time() - start_time
        avg_time_per_task = elapsed_time / completed_tasks if completed_tasks > 0 else 0
        remaining_time = avg_time_per_task * (total_tasks - completed_tasks)

        logger.info(f"Progress: {completed_tasks}/{total_tasks} models completed. "
                    f"Estimated time remaining: {remaining_time/60:.2f} minutes.")

    # Use multiprocessing to distribute tasks across available CPUs
    with Pool(cpu_count()) as pool:
        results = pool.imap_unordered(fit_models_for_bin_slice_wrapper, tasks)
        for fit_times in results:
            fitting_times.extend(fit_times)  # Aggregate fit times
            log_progress(fit_times)

    # Compute and log average fitting time
    if fitting_times:
        avg_fit_time = np.mean(fitting_times)
        logger.info(f"Average model fitting time: {avg_fit_time:.4f} seconds")
        with open(fitting_time_csv_path, "a") as f:
            f.write(f"Average,,{avg_fit_time:.4f}\n")

    logger.info("All models completed.")



# Main execution
if __name__ == "__main__":
    df = pd.read_csv("/scratch/mitroffgrp/Justin/data/Flash_IDs_6_100_Binomial_Z_04-02-26.csv", low_memory=False)
    df = subset_first_flashid_with_correct_trials_and_rt_ddm_new(df)
    
    # Print counts of sandboxId and log them
    sandbox_counts = df["SandboxId"].value_counts()
    logger.info("Counts of SandboxId values:\n" + str(sandbox_counts))
    
    # ✅ Drop any rows with missing BinomialZ after filtering and slice assignment
    df = df.dropna(subset=["BinomialZ"])
    logger.info(f"Rows remaining after dropping NaNs from BinomialZ: {len(df)}")



    df = assign_slices(df, num_slices)
    df = assign_bins_centered(df, bin_column='Binomial Z', num_bins=num_bins)
    
    # Print & log sandboxIds per slice
    for slice_id in range(num_slices):
        sandbox_ids_in_slice = df[df["slice_id"] == slice_id]["SandboxId"].unique().tolist()
        logger.info(f"Slice {slice_id}: {sandbox_ids_in_slice}")
        logger.info(f"Slice {slice_id} contains SandboxIds: {sandbox_ids_in_slice}")


    parallel_fitting(df, rt_column="TotalRT", num_scrambles=num_scrambles)

    logger.info(f"Processing complete. Results saved to {param_csv_path} and {descriptives_csv_path}.")
    logger.info(f"Full log saved at {log_file_path}.")

