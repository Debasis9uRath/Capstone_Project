import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

# Anchor project root to <CAPSTONE> directory and expose src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cleaning import DEFAULT_REPORT_PATH, update_report_block

DATA_DIR = PROJECT_ROOT / "data"
ALPHA = 0.05
SAMPLE_SEED = 42
SHAPIRO_SAMPLE_SIZE = 500


def main() -> None:
    train_imputed = pd.read_csv(DATA_DIR / "train_imputed.csv")
    n_total = len(train_imputed)

    # -------------------------------------------------------------------------
    # Test 1: Clear vs. Rain delivery time (Shapiro-Wilk -> Mann-Whitney U)
    # -------------------------------------------------------------------------
    clear_dt = train_imputed.loc[train_imputed["weather"] == "clear", "delivery_time_min"].to_numpy(dtype=float)
    rain_dt = train_imputed.loc[train_imputed["weather"] == "rain", "delivery_time_min"].to_numpy(dtype=float)

    rng = np.random.default_rng(SAMPLE_SEED)
    clear_sample = rng.choice(clear_dt, size=min(SHAPIRO_SAMPLE_SIZE, len(clear_dt)), replace=False)
    rain_sample = rng.choice(rain_dt, size=min(SHAPIRO_SAMPLE_SIZE, len(rain_dt)), replace=False)

    w_clear, p_clear = stats.shapiro(clear_sample)
    w_rain, p_rain = stats.shapiro(rain_sample)

    clear_normal = bool(p_clear >= ALPHA)
    rain_normal = bool(p_rain >= ALPHA)
    both_normal = clear_normal and rain_normal

    if both_normal:
        stat_1, p_val_1 = stats.ttest_ind(clear_dt, rain_dt, equal_var=False)
        test_1_name = "Welch's t-test (two-sided)"
        stat_1_str = f"t={stat_1:.6g}"
    else:
        stat_1, p_val_1 = stats.mannwhitneyu(clear_dt, rain_dt, alternative="two-sided")
        test_1_name = "Mann–Whitney U test (two-sided)"
        stat_1_str = f"U={stat_1:.6g}"

    decision_1 = (
        "Reject H₀: evidence indicates delivery-time distributions differ between clear and rain weather."
        if p_val_1 < ALPHA
        else "Fail to reject H₀: insufficient evidence that delivery-time distributions differ by weather."
    )

    # -------------------------------------------------------------------------
    # Test 2: Delivery time across all five cities (Kruskal-Wallis or ANOVA)
    # -------------------------------------------------------------------------
    cities = sorted(train_imputed["city"].unique())
    city_groups = [
        train_imputed.loc[train_imputed["city"] == c, "delivery_time_min"].to_numpy(dtype=float)
        for c in cities
    ]

    if both_normal:
        stat_2, p_val_2 = stats.f_oneway(*city_groups)
        test_2_name = "One-way ANOVA"
        stat_2_str = f"F={stat_2:.6g}"
    else:
        stat_2, p_val_2 = stats.kruskal(*city_groups)
        test_2_name = "Kruskal–Wallis test"
        stat_2_str = f"H={stat_2:.6g}"

    decision_2 = (
        "Reject H₀: at least one city exhibits a distinct delivery-time distribution."
        if p_val_2 < ALPHA
        else "Fail to reject H₀: results do not justify prioritizing one city over another for delivery-time interventions."
    )

    # -------------------------------------------------------------------------
    # Test 3: Payment mode and cancellation (Chi-square test of independence)
    # -------------------------------------------------------------------------
    contingency = pd.crosstab(train_imputed["payment_mode"], train_imputed["cancelled"]).sort_index()
    contingency = contingency.reindex(columns=[0, 1], fill_value=0)
    chi2_stat, p_val_3, dof_3, expected_freq = stats.chi2_contingency(contingency.to_numpy())
    expected_df = pd.DataFrame(expected_freq, index=contingency.index, columns=contingency.columns)

    decision_3 = (
        "Reject H₀: payment_mode and cancelled show a statistically significant association."
        if p_val_3 < ALPHA
        else "Fail to reject H₀: payment_mode and cancelled appear independent."
    )

    # -------------------------------------------------------------------------
    # Test 4: 95% confidence interval for mean delivery time
    # -------------------------------------------------------------------------
    dt_all = train_imputed["delivery_time_min"].to_numpy(dtype=float)
    mean_dt = float(np.mean(dt_all))
    std_dt = float(np.std(dt_all, ddof=1))
    se_dt = std_dt / np.sqrt(n_total)
    ci_low = mean_dt - 1.96 * se_dt
    ci_high = mean_dt + 1.96 * se_dt

    # -------------------------------------------------------------------------
    # Format Markdown section and write to reports/partA_data_audit.md
    # -------------------------------------------------------------------------
    obs_rows = "\n".join(
        f"| {mode} | {int(row[0])} | {int(row[1])} |"
        for mode, row in contingency.iterrows()
    )
    exp_rows = "\n".join(
        f"| {mode} | {row[0]:.3f} | {row[1]:.3f} |"
        for mode, row in expected_df.iterrows()
    )

    task8_md = "\n".join([
        "## Statistical hypothesis tests (imputed training split)",
        "",
        f"Evaluated on data/train_imputed.csv only (n={n_total}) at significance level α={ALPHA}. "
        f"Shapiro–Wilk normality checks use seed {SAMPLE_SEED} with {SHAPIRO_SAMPLE_SIZE} rows per weather group.",
        "",
        "### 1. Delivery time: clear vs. rain weather",
        "",
        "| Weather sample | Shapiro–Wilk W | p-value | Normality result |",
        "|---|---:|---:|---|",
        f"| Clear | {w_clear:.6f} | {p_clear:.6g} | {'Passes normality' if clear_normal else 'Rejects normality'} |",
        f"| Rain | {w_rain:.6f} | {p_rain:.6g} | {'Passes normality' if rain_normal else 'Rejects normality'} |",
        "",
        (
            "Both samples pass the Shapiro–Wilk test at α=0.05; accordingly, Welch's two-sample t-test is used."
            if both_normal
            else "Because normality is rejected on at least one weather sample at α=0.05, "
            "the two-sided Mann–Whitney U test is chosen over a parametric two-sample test, "
            "evaluated across all clear and rain rows in the imputed training set."
        ),
        "",
        "| H₀ | H₁ | Test | Statistic | p-value | α | Decision |",
        "|---|---|---|---|---:|---:|---|",
        f"| Clear and rain delivery-time distributions are identical. | Clear and rain delivery-time distributions differ. | {test_1_name} | {stat_1_str} | {p_val_1:.6g} | {ALPHA} | {decision_1} |",
        "",
        "### 2. Delivery time across all five cities",
        "",
        (
            "Following the step 1 normality check, One-way ANOVA is selected."
            if both_normal
            else "Following the step 1 normality check, the Kruskal–Wallis test is selected instead of one-way ANOVA "
            "because normality was rejected; it evaluates rank distributions across cities rather than means directly."
        ),
        "",
        "| H₀ | H₁ | Test | Statistic | p-value | α | Decision |",
        "|---|---|---|---|---:|---:|---|",
        f"| Delivery-time distributions are identical across all five cities. | At least one city has a distinct delivery-time distribution. | {test_2_name} | {stat_2_str} | {p_val_2:.6g} | {ALPHA} | {decision_2} |",
        "",
        "### 3. Payment mode and order cancellation",
        "",
        "Observed counts:",
        "",
        "| payment_mode | 0 | 1 |",
        "|---|---:|---:|",
        obs_rows,
        "",
        "Expected counts under independence:",
        "",
        "| payment_mode | 0 | 1 |",
        "|---|---:|---:|",
        exp_rows,
        "",
        "| H₀ | H₁ | Test | Statistic | Degrees of freedom | p-value | α | Decision |",
        "|---|---|---|---|---:|---:|---:|---|",
        f"| payment_mode and cancelled are independent. | payment_mode and cancelled are associated. | Chi-square test of independence | χ²={chi2_stat:.6g} | {dof_3} | {p_val_3:.6g} | {ALPHA} | {decision_3} |",
        "",
        "A statistically significant association here does not prove that payment mode causes cancellation, "
        "as unmeasured confounding factors in observational order data may influence both.",
        "",
        "### 4. 95% confidence interval for mean delivery time",
        "",
        f"Computed via x̄ ± 1.96 × s / √n (sample sd with ddof=1): n={n_total}, "
        f"x̄={mean_dt:.4f} minutes, s={std_dt:.4f} minutes, 95% CI [{ci_low:.4f}, {ci_high:.4f}] minutes.",
        "",
        "Under repeated sampling from this process, roughly 95% of intervals constructed this way "
        "would capture the true population mean delivery time.",
        "",
        "For test 1, a Type I error is concluding clear and rain delivery times differ when H₀ is true, "
        "whereas a Type II error is failing to detect a genuine difference when H₁ is true.",
    ])

    update_report_block(
        "<!-- TASK8_START -->",
        "<!-- TASK8_END -->",
        task8_md,
        DEFAULT_REPORT_PATH,
    )


if __name__ == "__main__":
    main()