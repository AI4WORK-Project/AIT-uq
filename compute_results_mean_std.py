import argparse
import pandas as pd


def compute_mean_std(csv_file):
    df = pd.read_csv(csv_file)

    # Clean column names and data (strip leading/trailing whitespace and accidental markdown **)
    df.columns = df.columns.str.replace("**", "", regex=False).str.strip()

    for col in df.columns:
        df[col] = df[col].astype(str).str.replace("**", "", regex=False)
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 1. Statistics for ALL metrics in the CSV
    means = df.mean()
    stds = df.std()  # Sample standard deviation (ddof=1)

    print("\n--- All Metrics (Mean ± Std) ---\n")
    for col in df.columns:
        print(f"{col}: {means[col]:.4f} ± {stds[col]:.4f}")

    # 2. Targeted Key Metrics
    target_columns = [
        "class empirical coverage",  # Accuracy
        "Top-1 Accuracy",            # Top-1 Accuracy
        "Test MSS",                  # MSS
        "Test MPIW",                 # MPIS
        "mean coverage",             # Mean Coverage
        "IoU largest boxes",         # IoU Large
        "IoU smallest boxes",        # IoU Small
    ]

    # Specific coordinate coverage columns required for Mean Coverage
    coord_cov_targets = ["Coverage cx", "Coverage cy", "Coverage w", "Coverage h"]

    print("\n--- Final Summary Metrics ---\n")

    # Case-insensitive lookup map
    col_lookup = {col.lower().strip(): col for col in df.columns}

    # Find present coordinate coverage columns
    coord_cols_found = [
        col_lookup[c.lower().strip()]
        for c in coord_cov_targets
        if c.lower().strip() in col_lookup
    ]

    for target_col in target_columns:
        normalized_target = target_col.lower().strip()

        if normalized_target == "mean coverage":
            if coord_cols_found:
                # Compute average coverage per row across the 4 coordinates, then get overall mean ± std
                row_mean_coverage = df[coord_cols_found].mean(axis=1)
                mean_cov = row_mean_coverage.mean()
                std_cov = row_mean_coverage.std()
                print(f"Mean Coverage ({', '.join(coord_cols_found)}): {mean_cov:.4f} ± {std_cov:.4f}")
            elif normalized_target in col_lookup:
                # Fallback to an explicit 'mean coverage' column if coordinate columns are missing
                actual_col = col_lookup[normalized_target]
                print(f"{actual_col}: {means[actual_col]:.4f} ± {stds[actual_col]:.4f}")
            else:
                print("Mean Coverage: N/A (Coordinate coverage columns not found in CSV)")
        elif normalized_target in col_lookup:
            actual_col = col_lookup[normalized_target]
            print(f"{actual_col}: {means[actual_col]:.4f} ± {stds[actual_col]:.4f}")
        else:
            print(f"{target_col}: N/A (Column not found in CSV)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute mean ± standard deviation for all CSV metrics and report targeted summary metrics."
    )
    parser.add_argument(
        "--file",
        dest="csv_file",
        required=True,
        help="Path to the input CSV file",
    )

    args = parser.parse_args()

    compute_mean_std(args.csv_file)