# %% [markdown]
# # Metadata Analysis

# %% [markdown]
# Here we converted all columns to float 64 and dropped WARM_UPS_SINCE_CODES_CLEARED (). total columns are 27. after dropping 26.

# %%
import pandas as pd
import numpy as np
import os
import re

# safe display: works in both notebooks and .py runs
try:
    from IPython.display import display as _ipy_display
    def show(x):
        _ipy_display(x)
except Exception:
    def show(x):
        # fallback for non-notebook contexts
        if isinstance(x, pd.DataFrame):
            print(x.to_string(max_rows=10, max_cols=200))
        else:
            print(x)

file_path = r"G:\BSCS\Semester 7\FYP\codes\Main\data\processed\merged_datasets.csv"

print(f"Reading: {file_path}")
print("Exists?", os.path.exists(file_path))

# Check if the file exists before attempting to load it
if not os.path.exists(file_path):
    print(f"Error: The file '{file_path}' was not found.")
else:
    # Load dataset
    df = pd.read_csv(file_path, index_col=False, low_memory=False)

    # Drop any accidental index column like "Unnamed: 0"
    for col in list(df.columns):
        if str(col).startswith("Unnamed:"):
            df = df.drop(columns=[col])

    # Ensure the column name is consistent
    if df.columns[0] != "ENGINE_RUN_TINE ()":
        df = df.rename(columns={df.columns[0]: "ENGINE_RUN_TINE ()"})

    # Drop unnecessary column if it exists (kept exactly as you had it)
    if "WARM_UPS_SINCE_CODES_CLEARED ()" in df.columns:
        df = df.drop(columns=["WARM_UPS_SINCE_CODES_CLEARED ()"])

    # --- Convert ENGINE_RUN_TINE to numeric (your original fix) ---
    col = "ENGINE_RUN_TINE ()"
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(r"[^\d\.\-]", "", regex=True)  # keep only digits, dot, minus
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- Convert ALL remaining columns to float64 safely ---
    def clean_to_numeric(s: pd.Series) -> pd.Series:
        s = s.astype(str).str.strip()
        s = s.str.replace(r"[^\d\.\-]+", "", regex=True)  # remove %, units, commas, etc.
        return pd.to_numeric(s, errors="coerce")

    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("float64")
        else:
            df[c] = clean_to_numeric(df[c]).astype("float64")

    # Replace inf with NaN just in case
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # --- Show results (always visible) ---

    print("\n--- Top rows of df ---")
    show(df.head())

    print("\n--- Metadata & Statistics ---")
    print(f"Shape: {df.shape}")
    show(df.describe())

    print("\n--- Dtypes (expect all float64) ---")
    print(df.dtypes)

    print("\nDone.")


# %%
# Display metadata information of the live df dataframe
df.info()

# %% [markdown]
# # Explortory Data Analysis (EDA)

# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Data Loading (already done in a previous cell, using the 'df' dataframe) ---
print("--- Using the loaded 'df' Dataset ---")



print("live df dataset shape:", df.shape)
print("\n")

# --- Statistical Summary (already done in a previous cell) ---
print("--- Statistical Summary of live Dataset ---")
print("live1.csv Metadata & Statistics:")
display(df.describe(include='all'))
print("\n")

# --- Data Cleaning for Correlation and Plotting ---
# Convert 'ABSOLUTE_BAROMETRIC_PRESSURE ()' to numeric, coercing errors
df['ABSOLUTE_BAROMETRIC_PRESSURE ()'] = pd.to_numeric(df['ABSOLUTE_BAROMETRIC_PRESSURE ()'], errors='coerce')

# Drop rows with any missing values (NaN) for correlation calculation and plotting
# This is done on a copy to keep the original combined_df intact for other potential uses
# Since we are only using 'df', we can dropna directly or create a copy if 'df' needs to be preserved
df_cleaned = df.dropna().copy()


print(f"Shape of cleaned data for plotting: {df_cleaned.shape}")
print("\n")


# --- Correlation Analysis ---
print("--- Correlation Analysis ---")
correlation_matrix = df_cleaned.corr(numeric_only=True)
# Get the specific correlation values
rpm_throttle_corr = correlation_matrix.loc['ENGINE_RPM ()', 'THROTTLE ()']
rpm_speed_corr = correlation_matrix.loc['ENGINE_RPM ()', 'VEHICLE_SPEED ()']
throttle_speed_corr = correlation_matrix.loc['THROTTLE ()', 'VEHICLE_SPEED ()']
load_temp_corr = correlation_matrix.loc['ENGINE_LOAD ()', 'COOLANT_TEMPERATURE ()']

# Print the values
print(f"Correlation between ENGINE_RPM() and THROTTLE(): {rpm_throttle_corr}")
print(f"Correlation between ENGINE_RPM() and VEHICLE_SPEED(): {rpm_speed_corr}")
print(f"Correlation between THROTTLE() and VEHICLE_SPEED(): {throttle_speed_corr}")
print(f"Correlation between ENGINE_LOAD() and COOLANT_TEMPERATURE(): {load_temp_corr}")
print("\n")

# --- Visualizations ---
print("--- Generating Visualizations ---")

# Generate and plot a correlation heatmap
plt.figure(figsize=(15, 12))
sns.heatmap(df_cleaned.corr(numeric_only=True), annot=False, cmap='coolwarm')
plt.title('Correlation Heatmap of Vehicle Sensor Data (Cleaned Data)')
plt.savefig('correlation_heatmap.png')
plt.show()

# Plot key time-series data
fig, axes = plt.subplots(3, 1, figsize=(15, 15))
# Sort data by run time for correct time series plotting
df_cleaned_sorted = df_cleaned.sort_values(by='ENGINE_RUN_TINE ()')


axes[0].plot(df_cleaned_sorted['ENGINE_RUN_TINE ()'], df_cleaned_sorted['ENGINE_RPM ()'])
axes[0].set_title('Engine RPM Over Time')
axes[0].set_xlabel('Engine Run Time (s)')
axes[0].set_ylabel('Engine RPM')

axes[1].plot(df_cleaned_sorted['ENGINE_RUN_TINE ()'], df_cleaned_sorted['ENGINE_LOAD ()'])
axes[1].set_title('Engine Load Over Time')
axes[1].set_xlabel('Engine Run Time (s)')
axes[1].set_ylabel('Engine Load (%)')

axes[2].plot(df_cleaned_sorted['ENGINE_RUN_TINE ()'], df_cleaned_sorted['COOLANT_TEMPERATURE ()'])
axes[2].set_title('Coolant Temperature Over Time')
axes[2].set_xlabel('Engine Run Time (s)')
axes[2].set_ylabel('Coolant Temperature $(^\circ C)$') # Corrected escape sequence
plt.tight_layout()
plt.savefig('time_series_plots.png')
plt.show()

# Plot scatter plot
plt.figure(figsize=(12, 8))
sns.scatterplot(x='THROTTLE ()', y='ENGINE_LOAD ()', hue='VEHICLE_SPEED ()', data=df_cleaned, palette='viridis', alpha=0.6)
plt.title('Engine Load vs. Throttle Position by Vehicle Speed')
plt.xlabel('Throttle Position (%)')
plt.ylabel('Engine Load (%)')
plt.legend(title='Vehicle Speed', loc='upper left')
plt.savefig('scatter_plot.png')
plt.show()

# %%
# Transpose the statistical summary of the df dataframe
print("--- Transposed Dataset Metadata & Statistics ---")
display(df.describe(include='all').T)
display(df.shape)

# %% [markdown]
# # 3.5.1 Sliding Window and Statistical Feature Extraction

# %%
# import numpy as np
# import pandas as pd

# # -----------------------------
# # Helper: rate of change
# # -----------------------------
# def calculate_rate_of_change(series):
#     """Calculates the rate of change (slope) of a time series."""
#     valid_series = series.dropna()
#     if len(valid_series) < 2:
#         return 0.0
#     x = valid_series.index.values
#     y = valid_series.values
#     if not (np.diff(x) == 1).all():
#         x = np.arange(len(valid_series))
#     slope, _ = np.polyfit(x, y, 1)
#     return slope

# # -----------------------------
# # Feature extraction for one window
# # -----------------------------
# def extract_window_features(window_data, source_column, time_column):
#     """Compute mean/std/min/max/roc for each numeric column in a window."""
#     window_features = {}
    
#     if source_column in window_data.columns and not window_data.empty:
#         window_features[source_column] = window_data[source_column].iloc[0]
#     else:
#         window_features[source_column] = 'unknown'
    
#     numeric_cols = window_data.select_dtypes(include=np.number).columns.tolist()
#     if time_column in numeric_cols:
#         numeric_cols.remove(time_column)
    
#     for col in numeric_cols:
#         series = window_data[col].dropna()
#         if not series.empty:
#             window_features[f'{col}_mean'] = series.mean()
#             window_features[f'{col}_std'] = series.std()
#             window_features[f'{col}_max'] = series.max()
#             window_features[f'{col}_min'] = series.min()
#             window_features[f'{col}_roc'] = calculate_rate_of_change(series)
#         else:
#             window_features[f'{col}_mean'] = np.nan
#             window_features[f'{col}_std'] = np.nan
#             window_features[f'{col}_max'] = np.nan
#             window_features[f'{col}_min'] = np.nan
#             window_features[f'{col}_roc'] = np.nan
#     return window_features

# # -----------------------------
# # Sliding window function
# # -----------------------------
# def create_sliding_windows(df, window_size, time_column, source_column,
#                            step_size=None, use_time=True):
#     """Creates sliding windows and extracts features."""
#     if step_size is None:
#         step_size = window_size
#     features_list = []

#     if use_time:
#         # Time-based windows
#         df_sorted = df.sort_values(by=time_column)
#         start_time = df_sorted[time_column].min()
#         end_time = df_sorted[time_column].max()
#         current_start = start_time
#         while current_start <= end_time:
#             current_end = current_start + window_size
#             window_data = df_sorted[(df_sorted[time_column] >= current_start) &
#                                     (df_sorted[time_column] < current_end)]
#             if not window_data.empty:
#                 features_list.append(extract_window_features(window_data, source_column, time_column))
#             current_start += step_size
#     else:
#         # Row-based windows
#         total_rows = len(df)
#         start_idx = 0
#         while start_idx < total_rows:
#             end_idx = start_idx + window_size
#             window_data = df.iloc[start_idx:end_idx]
#             if not window_data.empty:
#                 features_list.append(extract_window_features(window_data, source_column, time_column))
#             start_idx += step_size

#     return pd.DataFrame(features_list)

# # -----------------------------
# # PARAMETERS (adjust here)
# # -----------------------------
# time_column = "ENGINE_RUN_TINE ()"   # check spelling in your dataset
# source_column = "source"
# window_size = 15     # seconds (if use_time=True) OR rows (if use_time=False)
# step_size = 10       # stride
# use_time = True      # True = time-based, False = row-based

# # -----------------------------
# # Example: Apply to your merged dataset
# # -----------------------------
# # df = pd.read_csv("merged_dataset.csv")   # <- load your merged dataset
# # df[source_column] = "merged"             # optional: label source

# #clean NaNs
# df_clean = df.dropna(subset=[col for col in df.columns if col != source_column]).copy()

# #Generate sliding window features
# windowed_features_df = create_sliding_windows(
#     df_clean,
#     window_size=window_size,
#     step_size=step_size,
#     time_column=time_column,
#     source_column=source_column,
#     use_time=use_time
# )

# print("Final windowed dataset shape:", windowed_features_df.shape)
# display(windowed_features_df.head())
# # Save windowed_features_df dataset
# windowed_features_df.to_csv("windowed_dataset_1.csv", index=False)
    

# %% [markdown]
# ### Windowing 2nd approach

# %%
#SECOND APPROACH merging + windowing
import pandas as pd
import numpy as np
import glob
import os

# -----------------------------
# Helper: rate of change
# -----------------------------
def calculate_rate_of_change(series, time_index=None):
    valid_series = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid_series) < 2:
        return 0.0
    y = valid_series.values
    if np.all(y == y[0]):
        return 0.0
    if time_index is not None:
        x = time_index.loc[valid_series.index].values
    else:
        x = np.arange(len(valid_series))
    try:
        slope, _ = np.polyfit(x, y, 1)
        return float(slope)
    except np.linalg.LinAlgError:
        return 0.0

# -----------------------------
# Feature extraction for one window
# -----------------------------
def extract_window_features(window_data, source_column, time_column):
    window_features = {}
    window_features[source_column] = (
        window_data[source_column].iloc[0] if source_column in window_data.columns else "unknown"
    )
    numeric_cols = window_data.select_dtypes(include=np.number).columns.tolist()
    if time_column in numeric_cols:
        numeric_cols.remove(time_column)
    for col in numeric_cols:
        series = window_data[col].dropna()
        if series.empty:
            window_features[f"{col}_mean"] = np.nan
            window_features[f"{col}_std"]  = np.nan
            window_features[f"{col}_max"]  = np.nan
            window_features[f"{col}_min"]  = np.nan
            window_features[f"{col}_roc"]  = np.nan
        else:
            window_features[f"{col}_mean"] = series.mean()
            window_features[f"{col}_std"]  = series.std()
            window_features[f"{col}_max"]  = series.max()
            window_features[f"{col}_min"]  = series.min()
            window_features[f"{col}_roc"]  = calculate_rate_of_change(series, time_index=window_data[time_column])
    return window_features

# -----------------------------
# Sliding window function
# -----------------------------
def create_sliding_windows(df, window_size, time_column, source_column,
                           step_size=None, use_time=True, per_source=True):
    if step_size is None:
        step_size = window_size
    features_list = []

    def windows_for(df_block, label=None):
        nonlocal features_list
        df_sorted = df_block.sort_values(by=time_column).reset_index(drop=True)
        if use_time:
            start_time = df_sorted[time_column].min()
            end_time   = df_sorted[time_column].max()
            current    = start_time
            # same bound you used:
            while current + window_size <= end_time:
                nxt = current + window_size
                window_data = df_sorted[(df_sorted[time_column] >= current) &
                                        (df_sorted[time_column] <  nxt)]
                if not window_data.empty:
                    features_list.append(extract_window_features(window_data, source_column, time_column))
                current += step_size
            return start_time, end_time
        else:
            total_rows = len(df_sorted)
            i = 0
            while i < total_rows:
                j = i + window_size
                window_data = df_sorted.iloc[i:j]
                if not window_data.empty:
                    features_list.append(extract_window_features(window_data, source_column, time_column))
                i += step_size
            return None, None

    if per_source:
        for src, df_src in df.groupby(source_column):
            windows_for(df_src, label=src)
    else:
        windows_for(df, label=None)

    return pd.DataFrame(features_list)

# -----------------------------
# Merge CSV files + apply windowing
# -----------------------------
def merge_and_window(input_path, output_filepath, time_column, source_column,
                     window_size=15, step_size=10, use_time=True,
                     per_source=True, overwrite=False):
    """
    Merge all CSVs in folder, add source, apply sliding windows, save result.
    - Skip recompute if output exists unless overwrite=True.
    """
    # --- Skip if we already have it
    if (not overwrite) and os.path.exists(output_filepath):
        print(f"✅ Found existing windowed dataset: {output_filepath} — skipping recompute.")
        try:
            cached = pd.read_csv(output_filepath, low_memory=False)
            print(f"Loaded existing: shape={cached.shape}")
            return cached
        except Exception as e:
            print(f"Could not load existing file ({e}); recomputing...")

    csv_files = glob.glob(os.path.join(input_path, "*.csv"))
    if not csv_files:
        print(f"No CSV files found in {input_path}")
        return None

    all_dfs = []
    for file in sorted(csv_files):
        try:
            temp_df = pd.read_csv(file, low_memory=False)
            temp_df[source_column] = os.path.splitext(os.path.basename(file))[0]  # e.g., 'live1'
            all_dfs.append(temp_df)
            print(f"Loaded {os.path.basename(file):<20} rows={len(temp_df)}")
        except Exception as e:
            print(f"Skipping {file}, error: {e}")

    merged_df = pd.concat(all_dfs, ignore_index=True)

    # ensure time numeric and drop bad
    merged_df[time_column] = pd.to_numeric(merged_df[time_column], errors="coerce")
    merged_df = merged_df.dropna(subset=[time_column]).copy()

    # Small sanity print: per-source duration and estimated windows
    if use_time:
        print("\nPer-source durations & estimated window counts:")
        for src, g in merged_df.groupby(source_column):
            tmin, tmax = g[time_column].min(), g[time_column].max()
            n_est = max(0, int(np.floor((tmax - tmin - window_size) / step_size)) + 1)
            print(f"{src:<10}  span={tmax - tmin:6.1f}  est_windows={n_est}")

    windowed_df = create_sliding_windows(
        merged_df,
        window_size=window_size,
        step_size=step_size,
        time_column=time_column,
        source_column=source_column,
        use_time=use_time,
        per_source=per_source
    )

    windowed_df.to_csv(output_filepath, index=False)
    print(f"\n✅ Saved windowed dataset to {output_filepath}, shape={windowed_df.shape}")
    return windowed_df

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    input_folder = r"G:\BSCS\Semester 7\FYP\codes\Main\data\raw"
    output_file  = r"G:\BSCS\Semester 7\FYP\codes\Main\notebooks\windowed_dataset.csv"

    time_column   = "ENGINE_RUN_TINE ()"   # check exact header
    source_column = "source"
    window_size   = 15
    step_size     = 10
    use_time      = True

    # per_source=True  → many more windows (sum across each liveN)
    # per_source=False → treat all data as one timeline (usually far fewer windows)
    windowed_dataset = merge_and_window(
        input_folder,
        output_file,
        time_column,
        source_column,
        window_size,
        step_size,
        use_time,
        per_source=True,        # set to False if you want ~277-ish total windows
        overwrite=False         # set True to force recompute
    )

    print("\nHead of windowed data:")
    print(windowed_dataset.head().to_string(index=False) if windowed_dataset is not None else "None")


# %% [markdown]
# ### Windowing Date Analysis
# 
# The `windowed_features_df` DataFrame contains features extracted from the combined vehicle sensor data using a 60-second sliding window.
# 
# *   **Shape:** The DataFrame has been transformed into a shape of **(32, 126)**, meaning there are 32 windows (observations) and 126 features per window.
# *   **Columns:** The DataFrame includes features such as the mean, standard deviation, maximum, minimum, and rate of change for various sensor readings within each time window. It also includes a 'source' column to indicate whether the data in the window originated from the 'drive' or 'idle' dataset.
# *   **Data Types:** The majority of the feature columns are of numerical data types (float64), while the 'source' column is an object type (string).

# %%
import matplotlib.pyplot as plt
import seaborn as sns

# Display the shape and info of the windowed features dataframe
print("Shape of the windowed features dataframe:", windowed_dataset.shape)
print("\nInfo of the windowed features dataframe:")
display(windowed_dataset.info())

# Visualize the distribution of a few key features, differentiating by source
features_to_visualize = [
    'ENGINE_RPM ()_mean',
    'VEHICLE_SPEED ()_mean',
    'THROTTLE ()_mean',
    'ENGINE_LOAD ()_mean',
    'COOLANT_TEMPERATURE ()_mean'
]

plt.figure(figsize=(15, 10))
for i, feature in enumerate(features_to_visualize):
    plt.subplot(2, 3, i + 1)
    # The hue will now only show 'unknown' as the source
    sns.histplot(data=windowed_dataset, x=feature, hue='source', kde=True)
    plt.title(f'Distribution of {feature}')
plt.tight_layout()
plt.show()

# Plot a scatter plot of two relevant features, colored by source
plt.figure(figsize=(10, 6))
# The hue will now only show 'unknown' as the source
sns.scatterplot(data=windowed_dataset, x='ENGINE_RPM ()_mean', y='VEHICLE_SPEED ()_mean', hue='source')
plt.title('Mean Engine RPM vs. Mean Vehicle Speed by Source')
plt.xlabel('Mean Engine RPM')
plt.ylabel('Mean Vehicle Speed')
plt.show()

# %% [markdown]
# # 3.5.2 Data Scaling and Normalization

# %%
from sklearn.preprocessing import StandardScaler

# Separate features and the source column
# The 'source' column exists and will be included in the scaled_features_df
features_df = windowed_dataset.drop(columns=['source'])
source_data = windowed_dataset['source']

# Select only numerical columns for scaling
numerical_features = features_df.select_dtypes(include=np.number).columns

# Initialize the StandardScaler
scaler = StandardScaler()

# Apply standardization to the numerical features
scaled_features = scaler.fit_transform(features_df[numerical_features])

# Create a new DataFrame with scaled features
scaled_features_df = pd.DataFrame(scaled_features, columns=numerical_features)

# Add the source column back to the scaled features DataFrame
scaled_features_df['source'] = source_data.values

print("Scaled Features DataFrame:")
display(scaled_features_df.head())
display(scaled_features_df.shape)

# %%
# >>> Run this immediately after scaled_features_df is created
print("Scaled columns (sample):")
for c in scaled_features_df.columns:
    if 'VEHICLE' in c or 'ENGINE_RPM' in c or 'THROTTLE' in c:
        print(c)
# If you see a truncated name like 'VEHICLE_SPEE...)_mean', rename:
if any('VEHICLE_SPEE' in c for c in scaled_features_df.columns):
    scaled_features_df.rename(columns={c: c.replace('VEHICLE_SPEE...)_mean','VEHICLE_SPEED ()_mean') for c in scaled_features_df.columns if 'VEHICLE_SPEE' in c}, inplace=True)
    print("Fixed truncated VEHICLE_SPEED column names.")


# %% [markdown]
# # 3.6 Anomaly Injection Implementation
# 

# %% [markdown]
# # Task
# Generate Python code to implement anomaly injection into the scaled and windowed dataset based on the provided methodology for engine component wear and fuel efficiency use cases. Create a new column 'anomaly_label' to mark injected anomalies with 1 and normal data with 0. Also, generate a markdown text cell describing the anomaly injection process.

# %% [markdown]
# ## Create a copy of the scaled features dataframe
# 
# ### Subtask:
# Create a copy of the scaled features dataframe.
# 

# %%
# Create a copy of the scaled features dataframe for anomaly injection
scaled_features_anomalies_df = scaled_features_df.copy()

# Display the head of the new dataframe
display(scaled_features_anomalies_df.head())

# %% [markdown]
# ## Define and implement anomaly injection rules for engine component wear
# 
# ### Subtask:
# Define and implement anomaly injection rules for engine component wear by identifying windows that represent "normal" driving or idling conditions and simulating gradual mechanical failure by modifying relevant features within a selected subset of these windows in the copied DataFrame.
# 

# %% [markdown]
# **Reasoning**:
# Select normal windows and define anomaly injection rules for engine component wear by modifying relevant features in a subset of these windows in the copied DataFrame.
# 
# 

# %% [markdown]
# # Multi-class Anomaly Injection Code

# %% [markdown]
# ### What this code does
# 
# 1. Setup label columns
# 
# - anomaly_label → 0 (normal), 1 (anomaly)
# 
# - failure_type → 0 = normal, 1–6 = fault types
# 
# - severity_score → continuous 0–1 
#                                     {0.0 → Normal (no anomaly)
# 
#                                     0.2 → Mild
# 
#                                     0.4–0.5 → Moderate
# 
#                                     0.7 → Severe
# 
#                                     1.0 → Complete failure}
# 
# - severity_stage → discrete {0 Normal, 1 Mild, 2 Moderate, 3 Severe, 4 Failed}
# 
# 2. Candidate selection
# 
# - Picks “normal” windows by filtering out extremes in RPM and speed (15–85% quantiles).
# 
# - Shuffles them, then splits into 6 groups (EGR, InjectorRich, InjectorLean, TurboUnder, TurboOver, Catalytic).
# 
# 3. Injection
# 
# - For each group, modifies certain sensor features gradually (controlled by score).
# 
# Example:
# 
# EGR clogged → coolant temp ↑, manifold pressure ↑, timing advance ↓
# 
# Injector rich → fuel trims ↑, catalyst temp ↑
# 
# Injector lean → trims ↓, RPM_std ↑
# 
# Turbo underboost → manifold pressure ↓, load ↑
# 
# Turbo overboost → manifold pressure ↑, trims ↓
# 
# Catalytic clogging → catalyst temps ↑, load ↓

# %%
import numpy as np

# Ensure required columns exist
for col, default in [
    ('anomaly_label', 0),
    ('failure_type', 0),
    ('severity_score', 0.0),
    ('severity_stage', 0),
    ('time_to_failure', np.nan)
]:
    if col not in scaled_features_anomalies_df.columns:
        scaled_features_anomalies_df[col] = default

# Helper: map severity score → stage (0–4)
def map_stage(score: float) -> int:
    if score == 0:
        return 0  # Normal
    elif score <= 0.25:
        return 1  # Mild
    elif score <= 0.5:
        return 2  # Moderate
    elif score <= 0.75:
        return 3  # Severe
    else:
        return 4  # Failed

# Helper: compute severity from drift
def compute_severity(baseline_val, new_val, max_drift):
    drift = abs(new_val - baseline_val)
    return min(drift / max_drift, 1.0)  # cap at 1

np.random.seed(42)

# Candidate windows (avoid extremes)
rpm_low, rpm_high = scaled_features_anomalies_df['ENGINE_RPM ()_mean'].quantile([0.15, 0.85])
speed_low, speed_high = scaled_features_anomalies_df['VEHICLE_SPEED ()_mean'].quantile([0.15, 0.85])

normal_candidates = scaled_features_anomalies_df[
    (scaled_features_anomalies_df['ENGINE_RPM ()_mean'].between(rpm_low, rpm_high)) &
    (scaled_features_anomalies_df['VEHICLE_SPEED ()_mean'].between(speed_low, speed_high))
].index.tolist()

# Shuffle and split candidates across 6 fault types
np.random.shuffle(normal_candidates)
split_size = min(5, len(normal_candidates)//6)

EGR_idx         = normal_candidates[:split_size]
InjectorRich_idx= normal_candidates[split_size:2*split_size]
InjectorLean_idx= normal_candidates[2*split_size:3*split_size]
TurboUnder_idx  = normal_candidates[3*split_size:4*split_size]
TurboOver_idx   = normal_candidates[4*split_size:5*split_size]
Cat_idx         = normal_candidates[5*split_size:6*split_size]

# --- INJECTION RULES ---

# 1) EGR Valve Clogged
for idx in EGR_idx:
    base_temp = scaled_features_anomalies_df.loc[idx, 'COOLANT_TEMPERATURE ()_mean']
    scaled_features_anomalies_df.loc[idx, 'COOLANT_TEMPERATURE ()_mean'] += 10
    scaled_features_anomalies_df.loc[idx, 'INTAKE_MANIFOLD_PRESSURE ()_mean'] += 5
    scaled_features_anomalies_df.loc[idx, 'LONG_TERM_FUEL_TRIM_BANK_1 ()_mean'] += 8
    scaled_features_anomalies_df.loc[idx, 'TIMING_ADVANCE ()_mean'] -= 4
    
    severity = compute_severity(base_temp, scaled_features_anomalies_df.loc[idx, 'COOLANT_TEMPERATURE ()_mean'], max_drift=20)
    stage = map_stage(severity)
    ttf = (1 - severity) * 36  # EGR lifetime = 36 months
    
    scaled_features_anomalies_df.loc[idx, ['failure_type','anomaly_label','severity_score','severity_stage','time_to_failure']] = [1,1,severity,stage,ttf]

# 2) Injector Rich
for idx in InjectorRich_idx:
    base_trim = scaled_features_anomalies_df.loc[idx, 'LONG_TERM_FUEL_TRIM_BANK_1 ()_mean']
    scaled_features_anomalies_df.loc[idx, 'LONG_TERM_FUEL_TRIM_BANK_1 ()_mean'] += 12
    scaled_features_anomalies_df.loc[idx, 'SHORT_TERM_FUEL_TRIM_BANK_1 ()_mean'] += 10
    scaled_features_anomalies_df.loc[idx, 'CATALYST_TEMPERATURE_BANK1_SENSOR1 ()_mean'] += 8
    
    severity = compute_severity(base_trim, scaled_features_anomalies_df.loc[idx, 'LONG_TERM_FUEL_TRIM_BANK_1 ()_mean'], max_drift=25)
    stage = map_stage(severity)
    ttf = (1 - severity) * 12  # Injector lifetime = 12 months
    
    scaled_features_anomalies_df.loc[idx, ['failure_type','anomaly_label','severity_score','severity_stage','time_to_failure']] = [2,1,severity,stage,ttf]

# 3) Injector Lean
for idx in InjectorLean_idx:
    base_trim = scaled_features_anomalies_df.loc[idx, 'LONG_TERM_FUEL_TRIM_BANK_1 ()_mean']
    scaled_features_anomalies_df.loc[idx, 'LONG_TERM_FUEL_TRIM_BANK_1 ()_mean'] -= 12
    scaled_features_anomalies_df.loc[idx, 'SHORT_TERM_FUEL_TRIM_BANK_1 ()_mean'] -= 10
    scaled_features_anomalies_df.loc[idx, 'ENGINE_RPM ()_std'] += 6
    
    severity = compute_severity(base_trim, scaled_features_anomalies_df.loc[idx, 'LONG_TERM_FUEL_TRIM_BANK_1 ()_mean'], max_drift=25)
    stage = map_stage(severity)
    ttf = (1 - severity) * 12  # Injector lifetime = 12 months
    
    scaled_features_anomalies_df.loc[idx, ['failure_type','anomaly_label','severity_score','severity_stage','time_to_failure']] = [3,1,severity,stage,ttf]

# 4) Turbo Underboost
for idx in TurboUnder_idx:
    base_press = scaled_features_anomalies_df.loc[idx, 'INTAKE_MANIFOLD_PRESSURE ()_mean']
    scaled_features_anomalies_df.loc[idx, 'INTAKE_MANIFOLD_PRESSURE ()_mean'] -= 12
    scaled_features_anomalies_df.loc[idx, 'ENGINE_LOAD ()_mean'] += 6
    scaled_features_anomalies_df.loc[idx, 'THROTTLE ()_mean'] += 6
    
    severity = compute_severity(base_press, scaled_features_anomalies_df.loc[idx, 'INTAKE_MANIFOLD_PRESSURE ()_mean'], max_drift=20)
    stage = map_stage(severity)
    ttf = (1 - severity) * 24  # Turbo lifetime = 24 months
    
    scaled_features_anomalies_df.loc[idx, ['failure_type','anomaly_label','severity_score','severity_stage','time_to_failure']] = [4,1,severity,stage,ttf]

# 5) Turbo Overboost
for idx in TurboOver_idx:
    base_press = scaled_features_anomalies_df.loc[idx, 'INTAKE_MANIFOLD_PRESSURE ()_mean']
    scaled_features_anomalies_df.loc[idx, 'INTAKE_MANIFOLD_PRESSURE ()_mean'] += 12
    scaled_features_anomalies_df.loc[idx, 'ENGINE_RPM ()_mean'] += 6
    scaled_features_anomalies_df.loc[idx, 'LONG_TERM_FUEL_TRIM_BANK_1 ()_mean'] -= 6
    
    severity = compute_severity(base_press, scaled_features_anomalies_df.loc[idx, 'INTAKE_MANIFOLD_PRESSURE ()_mean'], max_drift=20)
    stage = map_stage(severity)
    ttf = (1 - severity) * 24  # Turbo lifetime = 24 months
    
    scaled_features_anomalies_df.loc[idx, ['failure_type','anomaly_label','severity_score','severity_stage','time_to_failure']] = [5,1,severity,stage,ttf]

# 6) Catalytic Converter Clogging
for idx in Cat_idx:
    base_temp = scaled_features_anomalies_df.loc[idx, 'CATALYST_TEMPERATURE_BANK1_SENSOR1 ()_mean']
    scaled_features_anomalies_df.loc[idx, 'CATALYST_TEMPERATURE_BANK1_SENSOR1 ()_mean'] += 15
    scaled_features_anomalies_df.loc[idx, 'CATALYST_TEMPERATURE_BANK1_SENSOR2 ()_mean'] += 12
    scaled_features_anomalies_df.loc[idx, 'ENGINE_LOAD ()_mean'] -= 8
    scaled_features_anomalies_df.loc[idx, 'THROTTLE ()_mean'] += 4
    
    severity = compute_severity(base_temp, scaled_features_anomalies_df.loc[idx, 'CATALYST_TEMPERATURE_BANK1_SENSOR1 ()_mean'], max_drift=30)
    stage = map_stage(severity)
    ttf = (1 - severity) * 48  # Catalytic converter lifetime = 48 months
    
    scaled_features_anomalies_df.loc[idx, ['failure_type','anomaly_label','severity_score','severity_stage','time_to_failure']] = [6,1,severity,stage,ttf]

# --- SUMMARY ---
print("Binary anomaly counts:")
print(scaled_features_anomalies_df['anomaly_label'].value_counts())
print("\nFailure type distribution:")
print(scaled_features_anomalies_df['failure_type'].value_counts())
print("\nSeverity stage distribution:")
print(scaled_features_anomalies_df['severity_stage'].value_counts())
print("\nTTF distribution (months):")
print(scaled_features_anomalies_df['time_to_failure'].describe())

# Save updated dataset with anomalies
scaled_features_anomalies_df.to_csv("windowed_with_anomalies.csv", index=False)
print("\n✅ Saved dataset with anomalies injected as 'windowed_with_anomalies.csv'")



