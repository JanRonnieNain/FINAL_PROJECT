# =============================================================================
# AQU-03: Turbidity vs. DO Generation — Engineering Data Systems Pipeline
# Course : Computer Programming 1 | Academic Year 2026
# Topic  : Turbidity vs. Dissolved Oxygen (DO) Generation
# Dataset: Multi-station aquatic sensor telemetry (74,758 records)
# Unique Filter: Station 3 (highest turbidity — most analytically informative)
# =============================================================================

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("[WARNING] plotly not installed. Run: pip install plotly")
    print("          Animation 1 (monthly trend) will be skipped.")

# ─── Directory Setup ──────────────────────────────────────────────────────────
OUTPUT_DIR = "outputs"
DATA_DIR   = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)


# =============================================================================
# CLASS 1 — DataIngestor
#   Responsibility: Load raw CSV, validate expected columns, save original copy
# =============================================================================
class DataIngestor:
    """Handles raw data ingestion from CSV with column validation."""

    REQUIRED_COLUMNS = [
        "station", "Date", "Time", "NITRATE(PPM)", "PH",
        "AMMONIA(mg/l)", "TEMP", "DO", "TURBIDITY",
        "MANGANESE(mg/l)", "label"
    ]

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.raw_df   = None

    def load(self) -> pd.DataFrame:
        """Load CSV and validate columns. Returns raw DataFrame."""
        try:
            print(f"[DataIngestor] Loading: {self.filepath}")
            df = pd.read_csv(self.filepath)

            # Validate all required columns are present
            missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
            if missing:
                raise ValueError(f"Missing columns: {missing}")

            self.raw_df = df
            print(f"[DataIngestor] Loaded {len(df):,} rows × {len(df.columns)} columns.")

            # Save original to data/ folder
            original_path = os.path.join(DATA_DIR, "dataset_original.csv")
            df.to_csv(original_path, index=False)
            print(f"[DataIngestor] Original saved → {original_path}")

            return df

        except FileNotFoundError:
            print(f"[ERROR] File not found: {self.filepath}")
            sys.exit(1)
        except ValueError as e:
            print(f"[ERROR] Data validation failed: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"[ERROR] Unexpected error during ingestion: {e}")
            sys.exit(1)


# =============================================================================
# CLASS 2 — DataCleaner
#   Responsibility: Fix nulls, remove duplicates, correct types, apply filter
# =============================================================================
class DataCleaner:
    """Automated data cleaning: nulls, duplicates, type correction, filtering."""

    NUMERIC_COLS = [
        "NITRATE(PPM)", "PH", "AMMONIA(mg/l)",
        "TEMP", "DO", "TURBIDITY", "MANGANESE(mg/l)"
    ]

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    # ── Step 1: Normalize station names ───────────────────────────────────────
    def _normalize_stations(self):
        """Standardize station name casing (station1 → Station1)."""
        try:
            self.df["station"] = self.df["station"].str.strip().str.title()
            # Edge case: 'Station1' has no space — fix manually
            self.df["station"] = self.df["station"].str.replace(
                r"^Station(\d+)$", r"Station \1", regex=True
            )
            print(f"[DataCleaner] Stations normalized: {self.df['station'].unique()}")
        except Exception as e:
            print(f"[WARNING] Station normalization failed: {e}")

    # ── Step 2: Parse datetime ─────────────────────────────────────────────────
    def _parse_datetime(self):
        """Parse Date string to datetime64. Forward-fill missing Time values."""
        try:
            self.df["Date"] = pd.to_datetime(
                self.df["Date"], format="%d-%m-%Y", errors="coerce"
            )
            null_dates = self.df["Date"].isna().sum()
            if null_dates:
                print(f"[DataCleaner] {null_dates} unparseable Date values set to NaT.")

            # Forward-fill missing Time values (51 nulls in dataset)
            null_times = self.df["Time"].isna().sum()
            if null_times:
                self.df["Time"] = self.df["Time"].ffill()
                print(f"[DataCleaner] {null_times} null Time values forward-filled.")

        except Exception as e:
            print(f"[WARNING] Datetime parsing failed: {e}")

    # ── Step 3: Handle missing numeric values ──────────────────────────────────
    def _handle_nulls(self):
        """Report and median-impute any remaining numeric nulls."""
        try:
            for col in self.NUMERIC_COLS:
                n_null = self.df[col].isna().sum()
                if n_null > 0:
                    median_val = self.df[col].median()
                    self.df[col] = self.df[col].fillna(median_val)
                    print(f"[DataCleaner] '{col}': {n_null} nulls imputed with median={median_val:.4f}")
                else:
                    print(f"[DataCleaner] '{col}': No nulls detected ✓")
        except Exception as e:
            print(f"[WARNING] Null handling failed: {e}")

    # ── Step 4: Remove duplicates ──────────────────────────────────────────────
    def _remove_duplicates(self):
        """Drop exact duplicate rows."""
        try:
            before = len(self.df)
            self.df = self.df.drop_duplicates()
            removed = before - len(self.df)
            print(f"[DataCleaner] Duplicates removed: {removed} (remaining: {len(self.df):,})")
        except Exception as e:
            print(f"[WARNING] Duplicate removal failed: {e}")

    # ── Step 5: Correct data types ─────────────────────────────────────────────
    def _correct_types(self):
        """Cast numeric columns to float64; label to int."""
        try:
            for col in self.NUMERIC_COLS:
                self.df[col] = pd.to_numeric(self.df[col], errors="coerce")
            self.df["label"] = self.df["label"].astype(int)
            print("[DataCleaner] Data types corrected ✓")
        except Exception as e:
            print(f"[WARNING] Type correction failed: {e}")

    # ── Step 6: Flag IQR outliers ──────────────────────────────────────────────
    def _flag_outliers(self):
        """Add boolean outlier flag columns for TURBIDITY and DO."""
        try:
            for col in ["TURBIDITY", "DO"]:
                Q1  = self.df[col].quantile(0.25)
                Q3  = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                flag_col = f"{col}_outlier"
                self.df[flag_col] = (
                    (self.df[col] < lower) | (self.df[col] > upper)
                )
                n_out = self.df[flag_col].sum()
                print(f"[DataCleaner] {col} outliers flagged: {n_out} "
                      f"({n_out/len(self.df)*100:.1f}%) "
                      f"[bounds: {lower:.2f} – {upper:.2f}]")
        except Exception as e:
            print(f"[WARNING] Outlier flagging failed: {e}")

    # ── Step 7: Unique filter — Station 3 ─────────────────────────────────────
    def _apply_unique_filter(self):
        """
        UNIQUE FILTER (required by project brief):
        Selects records from 'Station 3' only.
        Station 3 has the highest mean turbidity (39.22 NTU),
        making it the most analytically informative subset for AQU-03.
        """
        try:
            self.df_filtered = self.df[self.df["station"] == "Station 3"].copy()
            print(f"[DataCleaner] Unique filter applied → Station 3: "
                  f"{len(self.df_filtered):,} records retained.")
        except Exception as e:
            print(f"[WARNING] Unique filter failed: {e}")
            self.df_filtered = self.df.copy()

    # ── Public method ──────────────────────────────────────────────────────────
    def clean(self):
        """Run all cleaning steps in order. Returns (full_df, filtered_df)."""
        print("\n" + "="*60)
        print("  DATA CLEANING PIPELINE")
        print("="*60)
        self._normalize_stations()
        self._parse_datetime()
        self._handle_nulls()
        self._remove_duplicates()
        self._correct_types()
        self._flag_outliers()
        self._apply_unique_filter()

        # Save cleaned datasets
        cleaned_path  = os.path.join(DATA_DIR, "dataset_cleaned.csv")
        filtered_path = os.path.join(DATA_DIR, "dataset_station3.csv")
        self.df.to_csv(cleaned_path, index=False)
        self.df_filtered.to_csv(filtered_path, index=False)
        print(f"[DataCleaner] Cleaned dataset saved  → {cleaned_path}")
        print(f"[DataCleaner] Filtered dataset saved → {filtered_path}")

        return self.df, self.df_filtered


# =============================================================================
# CLASS 3 — StatisticalAnalyzer
#   Responsibility: Compute all required statistics using NumPy
# =============================================================================
class StatisticalAnalyzer:
    """
    Computes descriptive statistics, distribution analysis,
    correlation, and comparative group analysis using NumPy.
    """

    def __init__(self, df_full: pd.DataFrame, df_filtered: pd.DataFrame):
        self.df      = df_full        # All stations (for comparison)
        self.df_s3   = df_filtered    # Station 3 (unique filter subset)
        self.results = {}             # Store all computed results

    # ── 1. Descriptive Statistics (NumPy) ─────────────────────────────────────
    def descriptive_stats(self) -> dict:
        """
        Compute Mean, Median, Std Dev, Variance for TURBIDITY and DO.
        Uses NumPy arrays — mandatory per project requirements.
        """
        print("\n" + "-"*60)
        print("  DESCRIPTIVE STATISTICS (NumPy)")
        print("-"*60)

        results = {}
        try:
            for col in ["TURBIDITY", "DO"]:
                arr = np.array(self.df[col].dropna(), dtype=np.float64)

                mean   = np.mean(arr)
                median = np.median(arr)
                std    = np.std(arr, ddof=0)      # population std (NumPy default)
                var    = np.var(arr, ddof=0)
                mn     = np.min(arr)
                mx     = np.max(arr)
                q1     = np.percentile(arr, 25)
                q3     = np.percentile(arr, 75)
                skew   = stats.skew(arr)

                results[col] = {
                    "n":        len(arr),
                    "mean":     round(mean,   4),
                    "median":   round(median, 4),
                    "std":      round(std,    4),
                    "variance": round(var,    4),
                    "min":      round(mn,     4),
                    "max":      round(mx,     4),
                    "Q1":       round(q1,     4),
                    "Q3":       round(q3,     4),
                    "skewness": round(skew,   4),
                }

                print(f"\n  [{col}]")
                for k, v in results[col].items():
                    print(f"    {k:>10} : {v}")

        except Exception as e:
            print(f"[ERROR] Descriptive stats failed: {e}")

        self.results["descriptive"] = results
        return results

    # ── 2. Correlation Analysis ────────────────────────────────────────────────
    def correlation_analysis(self) -> dict:
        """
        Pearson correlation between TURBIDITY and DO (full dataset).
        Also computes a full correlation matrix for all numeric variables.
        """
        print("\n" + "-"*60)
        print("  CORRELATION ANALYSIS")
        print("-"*60)

        results = {}
        try:
            turb = np.array(self.df["TURBIDITY"].dropna(), dtype=np.float64)
            do   = np.array(self.df["DO"].dropna(),        dtype=np.float64)

            # Align lengths
            n = min(len(turb), len(do))
            turb, do = turb[:n], do[:n]

            # Manual Pearson using NumPy
            turb_c = turb - np.mean(turb)
            do_c   = do   - np.mean(do)
            r = np.sum(turb_c * do_c) / (n * np.std(turb) * np.std(do))

            # SciPy for p-value
            r_sci, p_val = stats.pearsonr(turb, do)

            print(f"  Pearson r (NumPy)   : {r:.6f}")
            print(f"  Pearson r (SciPy)   : {r_sci:.6f}")
            print(f"  p-value             : {p_val:.4e}")
            print(f"  Interpretation      : {'SIGNIFICANT (p<0.05)' if p_val < 0.05 else 'NOT SIGNIFICANT'}")
            print(f"  Engineering meaning : Near-zero r indicates turbidity is NOT a")
            print(f"                        reliable predictor of DO at field scale.")

            # Full numeric correlation matrix
            numeric_cols = ["NITRATE(PPM)", "PH", "AMMONIA(mg/l)",
                            "TEMP", "DO", "TURBIDITY", "MANGANESE(mg/l)"]
            corr_matrix = self.df[numeric_cols].corr(method="pearson")

            results["r_turbidity_DO"] = round(r, 6)
            results["p_value"]        = round(p_val, 6)
            results["corr_matrix"]    = corr_matrix

        except Exception as e:
            print(f"[ERROR] Correlation analysis failed: {e}")

        self.results["correlation"] = results
        return results

    # ── 3. Distribution Analysis ───────────────────────────────────────────────
    def distribution_analysis(self) -> dict:
        """
        Skewness, data spread (IQR), and outlier counts for TURBIDITY and DO.
        Also bins turbidity into 5 categories and computes mean DO per bin.
        """
        print("\n" + "-"*60)
        print("  DISTRIBUTION ANALYSIS")
        print("-"*60)

        results = {}
        try:
            for col in ["TURBIDITY", "DO"]:
                arr   = np.array(self.df[col].dropna(), dtype=np.float64)
                Q1    = np.percentile(arr, 25)
                Q3    = np.percentile(arr, 75)
                IQR   = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                n_out = int(np.sum((arr < lower) | (arr > upper)))

                results[col] = {
                    "IQR":           round(IQR, 4),
                    "lower_fence":   round(lower, 4),
                    "upper_fence":   round(upper, 4),
                    "n_outliers":    n_out,
                    "pct_outliers":  round(n_out / len(arr) * 100, 2),
                    "skewness":      round(stats.skew(arr), 4),
                    "kurtosis":      round(stats.kurtosis(arr), 4),
                }
                print(f"\n  [{col}]")
                for k, v in results[col].items():
                    print(f"    {k:>15} : {v}")

            # Turbidity binned analysis
            bins   = [0, 20, 30, 40, 50, 200]
            labels = ["Very Low (≤20)", "Low (20–30)",
                      "Moderate (30–40)", "High (40–50)", "Very High (>50)"]
            df_temp = self.df.copy()
            df_temp["turb_bin"] = pd.cut(
                df_temp["TURBIDITY"], bins=bins, labels=labels
            )
            bin_stats = df_temp.groupby("turb_bin", observed=True)["DO"].agg(
                ["mean", "std", "count"]
            ).reset_index()
            bin_stats.columns = ["Turbidity Bin", "Mean DO", "Std DO", "Count"]
            results["turbidity_bins"] = bin_stats

            print("\n  [DO by Turbidity Bin]")
            print(bin_stats.to_string(index=False))

        except Exception as e:
            print(f"[ERROR] Distribution analysis failed: {e}")

        self.results["distribution"] = results
        return results

    # ── 4. Comparative Analysis ────────────────────────────────────────────────
    def comparative_analysis(self) -> dict:
        """
        Compare TURBIDITY and DO across all three monitoring stations.
        Uses NumPy grouped computation and one-way ANOVA (SciPy).
        """
        print("\n" + "-"*60)
        print("  COMPARATIVE ANALYSIS — Stations 1 vs 2 vs 3")
        print("-"*60)

        results = {}
        try:
            station_groups = {}
            for station in self.df["station"].unique():
                subset = self.df[self.df["station"] == station]
                t_arr  = np.array(subset["TURBIDITY"], dtype=np.float64)
                d_arr  = np.array(subset["DO"],        dtype=np.float64)
                station_groups[station] = {"turb": t_arr, "do": d_arr}

                print(f"\n  [{station}]  n={len(t_arr):,}")
                print(f"    Turbidity  mean={np.mean(t_arr):.2f}  "
                      f"std={np.std(t_arr):.2f}  "
                      f"median={np.median(t_arr):.2f}")
                print(f"    DO         mean={np.mean(d_arr):.2f}  "
                      f"std={np.std(d_arr):.2f}  "
                      f"median={np.median(d_arr):.2f}")

            # One-way ANOVA for TURBIDITY across stations
            groups = [v["turb"] for v in station_groups.values()]
            f_stat, p_anova = stats.f_oneway(*groups)
            print(f"\n  [ANOVA — Turbidity across stations]")
            print(f"    F-statistic : {f_stat:.4f}")
            print(f"    p-value     : {p_anova:.4e}")
            print(f"    Result      : {'Stations differ significantly (p<0.05)' if p_anova < 0.05 else 'No significant difference'}")

            results["station_groups"] = station_groups
            results["anova_F"]  = round(f_stat,  4)
            results["anova_p"]  = round(p_anova, 6)

        except Exception as e:
            print(f"[ERROR] Comparative analysis failed: {e}")

        self.results["comparative"] = results
        return results

    # ── Run all ────────────────────────────────────────────────────────────────
    def run_all(self) -> dict:
        """Execute all four analysis modules."""
        print("\n" + "="*60)
        print("  STATISTICAL ANALYSIS PIPELINE")
        print("="*60)
        self.descriptive_stats()
        self.correlation_analysis()
        self.distribution_analysis()
        self.comparative_analysis()
        print("\n[StatisticalAnalyzer] All analyses complete ✓")
        return self.results


# =============================================================================
# CLASS 4 — Visualizer
#   Responsibility: Static plots (≥3) and animated plots (≥2)
# =============================================================================
class Visualizer:
    """
    Generates static and animated visualizations.
    Static  : Scatter, Histogram, Boxplot, Heatmap, Bar (5 total)
    Animated: Plotly time-series, Matplotlib rolling distribution (2 total)
    """

    COLORS = {
        "Station 1": "#2196F3",
        "Station 2": "#4CAF50",
        "Station 3": "#FF5722",
    }

    def __init__(self, df_full: pd.DataFrame, df_filtered: pd.DataFrame,
                 stats_results: dict):
        self.df      = df_full
        self.df_s3   = df_filtered
        self.results = stats_results

    # ─── STATIC PLOT 1 — Scatter: TURBIDITY vs DO ────────────────────────────
    def plot_scatter(self):
        """Scatter plot of Turbidity vs DO, colored by station + regression."""
        print("[Visualizer] Generating Static Plot 1: Scatter …")
        try:
            fig, ax = plt.subplots(figsize=(9, 6))
            fig.patch.set_facecolor("#0D1117")
            ax.set_facecolor("#161B22")

            for station, color in self.COLORS.items():
                sub = self.df[self.df["station"] == station]
                ax.scatter(sub["TURBIDITY"], sub["DO"],
                           c=color, alpha=0.25, s=4, label=station)

            # Regression line (full dataset)
            x = self.df["TURBIDITY"].values
            y = self.df["DO"].values
            m, b, r, p, se = stats.linregress(x, y)
            x_line = np.linspace(x.min(), x.max(), 300)
            ax.plot(x_line, m * x_line + b, color="white",
                    linewidth=2, linestyle="--",
                    label=f"Regression (r={r:.3f})")

            ax.set_xlabel("Turbidity (NTU)", color="white", fontsize=12)
            ax.set_ylabel("Dissolved Oxygen (mg/L)", color="white", fontsize=12)
            ax.set_title("Fig. 1 — Turbidity vs. Dissolved Oxygen\n"
                         "(All Stations | n = 74,758)",
                         color="white", fontsize=13, fontweight="bold")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")
            ax.legend(facecolor="#1E2530", labelcolor="white", fontsize=9)

            path = os.path.join(OUTPUT_DIR, "fig1_scatter_turbidity_DO.png")
            plt.tight_layout()
            plt.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            print(f"[Visualizer] Saved → {path}")

        except Exception as e:
            print(f"[ERROR] Scatter plot failed: {e}")

    # ─── STATIC PLOT 2 — Histogram + KDE ─────────────────────────────────────
    def plot_histogram(self):
        """Dual-panel histogram with KDE for TURBIDITY and DO."""
        print("[Visualizer] Generating Static Plot 2: Histogram …")
        try:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            fig.patch.set_facecolor("#0D1117")

            configs = [
                ("TURBIDITY", "NTU",   "#FF5722", axes[0]),
                ("DO",        "mg/L",  "#2196F3", axes[1]),
            ]

            for col, unit, color, ax in configs:
                ax.set_facecolor("#161B22")
                arr = self.df[col].dropna().values

                n_bins = 60
                counts, bin_edges = np.histogram(arr, bins=n_bins)
                bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

                ax.bar(bin_centers, counts,
                       width=(bin_edges[1] - bin_edges[0]) * 0.9,
                       color=color, alpha=0.7, label="Frequency")

                # KDE overlay
                kde  = stats.gaussian_kde(arr)
                x_kd = np.linspace(arr.min(), arr.max(), 300)
                y_kd = kde(x_kd) * len(arr) * (bin_edges[1] - bin_edges[0])
                ax.plot(x_kd, y_kd, color="white", linewidth=2, label="KDE")

                # Mean & Median lines
                ax.axvline(np.mean(arr), color="yellow",
                           linestyle="--", linewidth=1.5,
                           label=f"Mean={np.mean(arr):.2f}")
                ax.axvline(np.median(arr), color="lime",
                           linestyle=":",  linewidth=1.5,
                           label=f"Median={np.median(arr):.2f}")

                skew_val = stats.skew(arr)
                ax.set_title(f"Fig. 2 — {col} Distribution\n"
                             f"(skewness={skew_val:.3f})",
                             color="white", fontsize=11, fontweight="bold")
                ax.set_xlabel(f"{col} ({unit})", color="white")
                ax.set_ylabel("Frequency", color="white")
                ax.tick_params(colors="white")
                for spine in ax.spines.values():
                    spine.set_edgecolor("#444")
                ax.legend(facecolor="#1E2530", labelcolor="white", fontsize=8)

            path = os.path.join(OUTPUT_DIR, "fig2_histogram_turbidity_DO.png")
            plt.tight_layout()
            plt.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            print(f"[Visualizer] Saved → {path}")

        except Exception as e:
            print(f"[ERROR] Histogram plot failed: {e}")

    # ─── STATIC PLOT 3 — Boxplot per station ─────────────────────────────────
    def plot_boxplot(self):
        """Side-by-side boxplots of TURBIDITY and DO per monitoring station."""
        print("[Visualizer] Generating Static Plot 3: Boxplot …")
        try:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            fig.patch.set_facecolor("#0D1117")
            fig.suptitle("Fig. 3 — TURBIDITY & DO Distribution by Station",
                         color="white", fontsize=13, fontweight="bold")

            stations  = sorted(self.df["station"].unique())
            bp_colors = [self.COLORS[s] for s in stations]

            for ax, col in zip(axes, ["TURBIDITY", "DO"]):
                ax.set_facecolor("#161B22")
                data = [self.df[self.df["station"] == s][col].dropna().values
                        for s in stations]

                bp = ax.boxplot(data, patch_artist=True, notch=False,
                                medianprops=dict(color="white", linewidth=2))

                for patch, color in zip(bp["boxes"], bp_colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                for element in ["whiskers", "caps", "fliers"]:
                    for item in bp[element]:
                        item.set(color="white", linewidth=1)

                ax.set_xticklabels(stations, color="white", rotation=10)
                ax.set_ylabel(
                    "Turbidity (NTU)" if col == "TURBIDITY" else "DO (mg/L)",
                    color="white"
                )
                ax.set_title(col, color="white", fontweight="bold")
                ax.tick_params(colors="white")
                for spine in ax.spines.values():
                    spine.set_edgecolor("#444")

            path = os.path.join(OUTPUT_DIR, "fig3_boxplot_by_station.png")
            plt.tight_layout()
            plt.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            print(f"[Visualizer] Saved → {path}")

        except Exception as e:
            print(f"[ERROR] Boxplot failed: {e}")

    # ─── STATIC PLOT 4 — Correlation Heatmap ─────────────────────────────────
    def plot_heatmap(self):
        """Pearson correlation heatmap of all numeric sensor variables."""
        print("[Visualizer] Generating Static Plot 4: Heatmap …")
        try:
            numeric_cols = ["NITRATE(PPM)", "PH", "AMMONIA(mg/l)",
                            "TEMP", "DO", "TURBIDITY", "MANGANESE(mg/l)"]
            corr = self.df[numeric_cols].corr()
            labels = ["Nitrate", "pH", "Ammonia", "Temp",
                      "DO", "Turbidity", "Manganese"]

            fig, ax = plt.subplots(figsize=(9, 7))
            fig.patch.set_facecolor("#0D1117")
            ax.set_facecolor("#161B22")

            # Custom colormap: blue → white → red
            import matplotlib.colors as mcolors
            cmap = plt.cm.RdBu_r

            mat = corr.values
            im  = ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1)

            # Annotate
            for i in range(len(labels)):
                for j in range(len(labels)):
                    val = mat[i, j]
                    color = "black" if abs(val) > 0.5 else "white"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            color=color, fontsize=9, fontweight="bold")

            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=35, ha="right",
                               color="white", fontsize=9)
            ax.set_yticklabels(labels, color="white", fontsize=9)
            ax.set_title("Fig. 4 — Pearson Correlation Matrix\n(All Sensor Variables)",
                         color="white", fontsize=12, fontweight="bold")

            cbar = plt.colorbar(im, ax=ax)
            cbar.ax.yaxis.set_tick_params(color="white")
            plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

            path = os.path.join(OUTPUT_DIR, "fig4_correlation_heatmap.png")
            plt.tight_layout()
            plt.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            print(f"[Visualizer] Saved → {path}")

        except Exception as e:
            print(f"[ERROR] Heatmap failed: {e}")

    # ─── STATIC PLOT 5 — DO by Turbidity Bin (Bar) ───────────────────────────
    def plot_bin_bar(self):
        """Bar chart of mean DO ± std per turbidity category."""
        print("[Visualizer] Generating Static Plot 5: Turbidity-Bin Bar …")
        try:
            bins   = [0, 20, 30, 40, 50, 200]
            labels = ["Very Low\n(≤20)", "Low\n(20–30)",
                      "Moderate\n(30–40)", "High\n(40–50)", "Very High\n(>50)"]
            df_t = self.df.copy()
            df_t["turb_bin"] = pd.cut(df_t["TURBIDITY"],
                                      bins=bins, labels=labels)
            grp = df_t.groupby("turb_bin", observed=True)["DO"].agg(
                ["mean", "std", "count"]
            ).reset_index()

            fig, ax = plt.subplots(figsize=(10, 6))
            fig.patch.set_facecolor("#0D1117")
            ax.set_facecolor("#161B22")

            x      = np.arange(len(grp))
            colors = ["#1E90FF", "#32CD32", "#FFD700", "#FF8C00", "#FF3030"]

            bars = ax.bar(x, grp["mean"], yerr=grp["std"],
                          color=colors, alpha=0.85,
                          error_kw=dict(ecolor="white", capsize=5, linewidth=1.5),
                          width=0.6)

            # Annotate bars with count
            for bar, count in zip(bars, grp["count"]):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.3,
                        f"n={count:,}", ha="center",
                        color="white", fontsize=8)

            ax.set_xticks(x)
            ax.set_xticklabels(grp["turb_bin"], color="white", fontsize=10)
            ax.set_ylabel("Mean DO (mg/L)", color="white", fontsize=11)
            ax.set_xlabel("Turbidity Category (NTU)", color="white", fontsize=11)
            ax.set_title("Fig. 5 — Mean Dissolved Oxygen by Turbidity Category\n"
                         "(Error bars = ±1 std dev)",
                         color="white", fontsize=12, fontweight="bold")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")

            path = os.path.join(OUTPUT_DIR, "fig5_DO_by_turbidity_bin.png")
            plt.tight_layout()
            plt.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            print(f"[Visualizer] Saved → {path}")

        except Exception as e:
            print(f"[ERROR] Bin bar chart failed: {e}")

    # ─── ANIMATED PLOT 1 — Plotly: Monthly Trend Animation ───────────────────
    def animate_monthly_trend(self):
        """
        Animated Plotly line chart: monthly mean TURBIDITY and DO per station,
        animated frame-by-frame across 12 months.
        """
        print("[Visualizer] Generating Animation 1: Monthly Trend (Plotly) …")
        if not PLOTLY_AVAILABLE:
            print("[SKIP] plotly not installed. Run: pip install plotly")
            return
        try:
            df_t = self.df.copy()
            df_t["Month"] = pd.to_datetime(
                df_t["Date"], format="%d-%m-%Y", errors="coerce"
            ).dt.to_period("M").astype(str)

            monthly = df_t.groupby(["Month", "station"])[
                ["TURBIDITY", "DO"]
            ].mean().reset_index().sort_values("Month")

            months = sorted(monthly["Month"].unique())

            # Build frames
            frames = []
            for i, month in enumerate(months):
                subset = monthly[monthly["Month"] <= month]
                frame_traces = []
                for station in sorted(subset["station"].unique()):
                    s_data = subset[subset["station"] == station]
                    frame_traces.append(
                        go.Scatter(x=s_data["Month"].tolist(),
                                   y=s_data["TURBIDITY"].tolist(),
                                   name=f"{station} – Turbidity",
                                   mode="lines+markers",
                                   line=dict(width=2),
                                   visible=True)
                    )
                    frame_traces.append(
                        go.Scatter(x=s_data["Month"].tolist(),
                                   y=s_data["DO"].tolist(),
                                   name=f"{station} – DO",
                                   mode="lines+markers",
                                   line=dict(width=2, dash="dot"),
                                   visible=True)
                    )
                frames.append(go.Frame(data=frame_traces, name=month))

            # Initial data (first month)
            init_data = frames[0].data if frames else []

            fig = go.Figure(
                data=list(init_data),
                frames=frames,
                layout=go.Layout(
                    title="Animation 1 — Monthly Mean Turbidity & DO per Station",
                    xaxis=dict(title="Month", color="white",
                               gridcolor="#333"),
                    yaxis=dict(title="Value (NTU or mg/L)", color="white",
                               gridcolor="#333"),
                    paper_bgcolor="#0D1117",
                    plot_bgcolor="#161B22",
                    font=dict(color="white"),
                    legend=dict(bgcolor="#1E2530"),
                    updatemenus=[dict(
                        type="buttons", showactive=False,
                        buttons=[
                            dict(label="▶ Play",
                                 method="animate",
                                 args=[None, {"frame": {"duration": 700,
                                                        "redraw": True},
                                              "fromcurrent": True}]),
                            dict(label="⏸ Pause",
                                 method="animate",
                                 args=[[None], {"frame": {"duration": 0},
                                                "mode": "immediate"}])
                        ]
                    )],
                    sliders=[dict(
                        steps=[dict(args=[[f.name],
                                         {"frame": {"duration": 300,
                                                    "redraw": True},
                                          "mode": "immediate"}],
                                    label=f.name,
                                    method="animate")
                               for f in frames],
                        transition={"duration": 300},
                        x=0.1, len=0.85,
                        currentvalue=dict(prefix="Month: ",
                                          visible=True, color="white"),
                    )]
                )
            )

            path = os.path.join(OUTPUT_DIR, "anim1_monthly_trend.html")
            fig.write_html(path)
            print(f"[Visualizer] Saved → {path}")

        except Exception as e:
            print(f"[ERROR] Plotly animation failed: {e}")

    # ─── ANIMATED PLOT 2 — Matplotlib: Rolling DO Distribution ───────────────
    def animate_rolling_DO(self):
        """
        Matplotlib animation: rolling 7-day mean DO at Station 3,
        frame-by-frame over time, saved as GIF.
        """
        print("[Visualizer] Generating Animation 2: Rolling DO (Matplotlib) …")
        try:
            df_t = self.df_s3.copy()
            df_t["Date_parsed"] = pd.to_datetime(
                df_t["Date"], format="%d-%m-%Y", errors="coerce"
            )
            df_t = df_t.dropna(subset=["Date_parsed"])
            df_t = df_t.sort_values("Date_parsed")

            # Daily mean DO at Station 3
            daily = df_t.groupby("Date_parsed")[["DO", "TURBIDITY"]].mean().reset_index()
            daily = daily.sort_values("Date_parsed").reset_index(drop=True)

            # Rolling 7-day mean
            daily["DO_roll"]   = daily["DO"].rolling(7,   min_periods=1).mean()
            daily["TURB_roll"] = daily["TURBIDITY"].rolling(7, min_periods=1).mean()

            # Sample every 3rd row for animation speed
            daily = daily.iloc[::3].reset_index(drop=True)
            n     = len(daily)

            fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
            fig.patch.set_facecolor("#0D1117")
            for ax in axes:
                ax.set_facecolor("#161B22")

            line_do,   = axes[0].plot([], [], color="#2196F3", linewidth=2)
            fill_do    = axes[0].fill_between([], [], alpha=0)
            line_turb, = axes[1].plot([], [], color="#FF5722", linewidth=2)

            axes[0].set_xlim(daily["Date_parsed"].min(),
                             daily["Date_parsed"].max())
            axes[0].set_ylim(daily["DO_roll"].min() - 1,
                             daily["DO_roll"].max() + 1)
            axes[1].set_xlim(daily["Date_parsed"].min(),
                             daily["Date_parsed"].max())
            axes[1].set_ylim(daily["TURB_roll"].min() - 2,
                             daily["TURB_roll"].max() + 2)

            axes[0].set_ylabel("Rolling DO (mg/L)", color="white")
            axes[1].set_ylabel("Rolling Turbidity (NTU)", color="white")
            axes[1].set_xlabel("Date", color="white")
            axes[0].set_title("Animation 2 — Rolling 7-Day Mean: DO & Turbidity "
                              "(Station 3)",
                              color="white", fontsize=11, fontweight="bold")
            for ax in axes:
                ax.tick_params(colors="white", rotation=20)
                for spine in ax.spines.values():
                    spine.set_edgecolor("#444")

            time_text = axes[0].text(0.02, 0.92, "", transform=axes[0].transAxes,
                                     color="white", fontsize=9)

            def init():
                line_do.set_data([], [])
                line_turb.set_data([], [])
                return line_do, line_turb

            def update(frame):
                x = daily["Date_parsed"].iloc[:frame + 1]
                line_do.set_data(x,   daily["DO_roll"].iloc[:frame + 1])
                line_turb.set_data(x, daily["TURB_roll"].iloc[:frame + 1])
                time_text.set_text(
                    str(daily["Date_parsed"].iloc[frame].date())
                )
                return line_do, line_turb, time_text

            ani = animation.FuncAnimation(
                fig, update, frames=n, init_func=init,
                interval=80, blit=True
            )

            path = os.path.join(OUTPUT_DIR, "anim2_rolling_DO_station3.gif")
            ani.save(path, writer="pillow", fps=15, dpi=90)
            plt.close()
            print(f"[Visualizer] Saved → {path}")

        except Exception as e:
            print(f"[ERROR] Matplotlib animation failed: {e}")
            print(f"       (Tip: ensure 'pillow' is installed: pip install pillow)")

    # ─── Run all ───────────────────────────────────────────────────────────────
    def run_all(self):
        """Generate all static plots and animations."""
        print("\n" + "="*60)
        print("  VISUALIZATION PIPELINE")
        print("="*60)
        self.plot_scatter()
        self.plot_histogram()
        self.plot_boxplot()
        self.plot_heatmap()
        self.plot_bin_bar()
        self.animate_monthly_trend()
        self.animate_rolling_DO()
        print("[Visualizer] All visualizations complete ✓")


# =============================================================================
# CLASS 5 — PipelineOrchestrator
#   Responsibility: Wire all classes together; single entry point
# =============================================================================
class PipelineOrchestrator:
    """
    Top-level controller that wires DataIngestor → DataCleaner →
    StatisticalAnalyzer → Visualizer in sequence.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath

    def run(self):
        print("\n" + "█"*60)
        print("  AQU-03 ENGINEERING DATA SYSTEMS PIPELINE")
        print("  Turbidity vs. Dissolved Oxygen Generation")
        print("█"*60 + "\n")

        # ── Stage 1: Ingest ───────────────────────────────────────────────────
        ingestor = DataIngestor(self.filepath)
        raw_df   = ingestor.load()

        # ── Stage 2: Clean ────────────────────────────────────────────────────
        cleaner           = DataCleaner(raw_df)
        full_df, df_s3    = cleaner.clean()

        # ── Stage 3: Analyze ──────────────────────────────────────────────────
        analyzer          = StatisticalAnalyzer(full_df, df_s3)
        stats_results     = analyzer.run_all()

        # ── Stage 4: Visualize ────────────────────────────────────────────────
        visualizer        = Visualizer(full_df, df_s3, stats_results)
        visualizer.run_all()

        # ── Done ──────────────────────────────────────────────────────────────
        print("\n" + "█"*60)
        print("  PIPELINE COMPLETE")
        print(f"  Plots saved in  : {os.path.abspath(OUTPUT_DIR)}/")
        print(f"  Data saved in   : {os.path.abspath(DATA_DIR)}/")
        print("█"*60 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    # ── Dataset path ──────────────────────────────────────────────────────────
    # Place your CSV inside the data/ folder OR pass a path as a CLI argument.
    # Example: python main.py data/Dataset2222222.csv
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        dataset_path = os.path.join(DATA_DIR, "dataset_original.csv")
        if not os.path.exists(dataset_path):
            # Fallback: look in current directory
            dataset_path = "data/Dataset2222222.csv"

    orchestrator = PipelineOrchestrator(dataset_path)
    orchestrator.run()
