"""
Behavioural feature engineering for the Customer Wellbeing Signals model.

The raw data gives six monthly snapshots per customer (Apr -> Sep 2005):
  * repayment status   pay_0 (Sep) ... pay_6 (Apr)
        -2 = no spend, -1 = paid in full, 0 = revolving (paid something, carried a balance),
         1..9 = months behind
  * statement balance  bill_amt1 (Sep) ... bill_amt6 (Apr)
  * amount paid        pay_amt1 (Sep) ... pay_amt6 (Apr)

Raw monthly columns tell you *where* someone is. Financial stress shows up in *how things
are moving*: balances creeping toward the limit, repayments covering less of each bill,
a first missed payment after months of paying in full. Every feature below is built to
capture a direction, a pattern or a change in habit, not a single snapshot.

Demographics (sex, education, marriage, age) are deliberately NOT model inputs.
They are only used afterwards to audit the model for fairness.
"""

import numpy as np
import pandas as pd

STATUS = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]          # newest -> oldest
BILL = [f"bill_amt{i}" for i in range(1, 7)]                              # newest -> oldest
PAID = [f"pay_amt{i}" for i in range(1, 7)]                               # newest -> oldest

# Plain-English names, used in charts and in the per-customer "why" explanations.
FEATURE_LABELS = {
    "status_now": "Repayment status this month",
    "months_behind_6m": "Months behind on repayments (last 6)",
    "worst_delay_6m": "Longest repayment delay (months)",
    "late_streak_now": "Consecutive late months, up to now",
    "status_trend": "Repayments slipping later over time",
    "first_slip_recent": "First ever slip happened in the last 2 months",
    "paid_in_full_share": "Share of months paid in full",
    "revolving_share": "Share of months carrying a balance",
    "util_now": "Credit used this month (% of limit)",
    "util_mean_6m": "Average credit used (6 months)",
    "util_slope": "Credit use trending up",
    "util_max_6m": "Peak credit used (6 months)",
    "months_over_90pct": "Months above 90% of limit",
    "headroom_now": "Room left on the limit",
    "coverage_recent": "Repayments covering the bill (last 2 months)",
    "coverage_older": "Repayments covering the bill (earlier months)",
    "coverage_drop": "Drop in how much of the bill gets repaid",
    "zero_pay_months": "Months with a bill but no repayment",
    "token_pay_months": "Months paying under 10% of the bill",
    "payment_volatility": "Repayment amounts swinging month to month",
    "payment_shock": "Recent repayments vs usual repayments",
    "balance_growth": "Balance growth over 6 months",
    "balance_up_streak": "Months in a row the balance has grown",
    "limit_bal": "Credit limit",
}


def _slope(mat: np.ndarray) -> np.ndarray:
    """Least-squares slope across columns ordered oldest -> newest (per row)."""
    x = np.arange(mat.shape[1], dtype=float)
    x = x - x.mean()
    return (mat - mat.mean(axis=1, keepdims=True)) @ x / (x ** 2).sum()


def _streak(bool_mat: np.ndarray) -> np.ndarray:
    """Length of the run of True values starting at column 0 (column 0 = most recent)."""
    out = np.zeros(bool_mat.shape[0], dtype=int)
    alive = np.ones(bool_mat.shape[0], dtype=bool)
    for j in range(bool_mat.shape[1]):
        alive &= bool_mat[:, j]
        out += alive
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    status = df[STATUS].to_numpy(float)                  # newest -> oldest
    bill = df[BILL].to_numpy(float)
    paid = df[PAID].to_numpy(float)
    limit = df["limit_bal"].to_numpy(float)

    f = pd.DataFrame(index=df.index)

    # --- Repayment behaviour -------------------------------------------------
    late = status > 0
    f["status_now"] = status[:, 0]
    f["months_behind_6m"] = late.sum(axis=1)
    f["worst_delay_6m"] = np.clip(status, 0, None).max(axis=1)
    f["late_streak_now"] = _streak(late)
    f["status_trend"] = _slope(status[:, ::-1])          # +ve = getting later
    never_late_before = ~late[:, 2:].any(axis=1)
    f["first_slip_recent"] = (late[:, :2].any(axis=1) & never_late_before).astype(int)
    f["paid_in_full_share"] = (status == -1).mean(axis=1)
    f["revolving_share"] = (status == 0).mean(axis=1)

    # --- Credit utilisation --------------------------------------------------
    util = np.clip(bill / limit[:, None], -0.5, 2.0)
    f["util_now"] = util[:, 0]
    f["util_mean_6m"] = util.mean(axis=1)
    f["util_slope"] = _slope(util[:, ::-1])               # +ve = using more credit over time
    f["util_max_6m"] = util.max(axis=1)
    f["months_over_90pct"] = (util > 0.9).sum(axis=1)
    f["headroom_now"] = 1 - util[:, 0]

    # --- Repayment coverage: does what they pay keep up with what they owe? ---
    # pay_amt in month t settles the statement from month t+1 (one column older).
    prev_bill = bill[:, 1:]                               # 5 bills that later got a payment
    pay_vs = paid[:, :-1]
    owed = prev_bill > 0
    coverage = np.where(owed, np.clip(pay_vs / np.where(owed, prev_bill, 1), 0, 1.5), np.nan)
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        recent = np.nanmean(coverage[:, :2], axis=1)
        older = np.nanmean(coverage[:, 2:], axis=1)
    f["coverage_recent"] = np.nan_to_num(recent, nan=1.0)
    f["coverage_older"] = np.nan_to_num(older, nan=1.0)
    f["coverage_drop"] = f["coverage_older"] - f["coverage_recent"]   # +ve = paying off less than before
    f["zero_pay_months"] = (owed & (pay_vs == 0)).sum(axis=1)
    f["token_pay_months"] = (owed & (pay_vs > 0) & (pay_vs < 0.1 * prev_bill)).sum(axis=1)

    # --- Stability of repayment habit ----------------------------------------
    mean_pay = paid.mean(axis=1)
    f["payment_volatility"] = np.where(mean_pay > 0, paid.std(axis=1) / np.where(mean_pay > 0, mean_pay, 1), 0)
    usual = paid[:, 2:].mean(axis=1)
    f["payment_shock"] = np.log1p(paid[:, :2].mean(axis=1)) - np.log1p(usual)   # -ve = paying less than usual

    # --- Balance trajectory --------------------------------------------------
    f["balance_growth"] = np.clip((bill[:, 0] - bill[:, 5]) / limit, -2, 2)
    f["balance_up_streak"] = _streak(bill[:, :-1] > bill[:, 1:])

    f["limit_bal"] = limit
    return f


def protected_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """Demographics kept aside for the fairness audit only."""
    out = pd.DataFrame(index=df.index)
    out["sex"] = np.where(df["sex:1"] == 1, "Male", "Female")
    out["age_band"] = pd.cut(df["age"], [0, 29, 39, 49, 120], labels=["21-29", "30-39", "40-49", "50+"])
    edu = df[[c for c in df.columns if c.startswith("education:")]].idxmax(axis=1).str.split(":").str[1].astype(int)
    out["education"] = edu.map({1: "Postgrad", 2: "University", 3: "High school"}).fillna("Other")
    return out
