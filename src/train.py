"""
Train the Customer Wellbeing Signals model, score every customer, and write the outputs.

    python src/train.py

Outputs
  outputs/metrics.json          model performance + fairness audit numbers
  outputs/customer_scores.csv     wellbeing score, care tier and top 3 reasons for each test customer
  outputs/model.txt             the trained LightGBM model
"""

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

from features import FEATURE_LABELS, build_features, protected_attributes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42

# Care tiers on the 0-100 wellbeing score (100 = financially comfortable).
TIERS = [
    (0, 50, "Reach out now"),
    (50, 70, "Check in"),
    (70, 85, "Keep an eye"),
    (85, 101, "Doing okay"),
]
CARE_ACTION = {
    "Reach out now": "Personal call from a trained hardship specialist, offer a repayment pause or plan",
    "Check in": "Friendly check-in, flexible due dates, budgeting support",
    "Keep an eye": "Helpful money-tips content, payment reminders on request",
    "Doing okay": "No intervention, business as usual",
}


def tier_of(score: pd.Series) -> pd.Series:
    labels = [t[2] for t in TIERS]
    bins = [TIERS[0][0]] + [t[1] for t in TIERS]
    return pd.cut(score, bins=bins, labels=labels, right=False)


def load():
    raw = pd.read_csv(ROOT / "data" / "credit_card_clean.csv")
    X = build_features(raw)
    y = raw["default.payment.next.month"].astype(int)
    prot = protected_attributes(raw)
    return raw, X, y, prot


def main():
    raw, X, y, prot = load()
    X_tr, X_te, y_tr, y_te, p_tr, p_te = train_test_split(
        X, y, prot, test_size=0.3, stratify=y, random_state=SEED
    )

    # Baseline: logistic regression on the same behavioural features
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    baseline.fit(X_tr, y_tr)
    base_p = baseline.predict_proba(X_te)[:, 1]

    # Main model: gradient boosted trees, kept small and regularised
    params = dict(
        n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
        random_state=SEED, verbose=-1,
    )
    model = lgb.LGBMClassifier(**params)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_auc = cross_val_score(lgb.LGBMClassifier(**params), X_tr, y_tr, cv=cv, scoring="roc_auc")
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]

    # Score and tier every test customer
    score = pd.Series(np.round(100 * (1 - p)).astype(int), index=X_te.index, name="wellbeing_score")
    tier = tier_of(score)

    # Plain-English reasons for each customer (SHAP)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_te)
    sv = sv[1] if isinstance(sv, list) else sv
    sv_df = pd.DataFrame(sv, index=X_te.index, columns=X_te.columns)
    sv_df.to_parquet(OUT / "shap_test.parquet")

    reasons = []
    for idx in X_te.index:
        row = sv_df.loc[idx].sort_values(ascending=False)
        reasons.append([FEATURE_LABELS[c] for c in row.index[:3] if row[c] > 0])

    scores = pd.DataFrame({
        "customer_ref": [f"M{i:05d}" for i in X_te.index],
        "wellbeing_score": score.values,
        "care_tier": tier.values,
        "suggested_care": tier.map(CARE_ACTION).values,
        "why_1": [r[0] if len(r) > 0 else "" for r in reasons],
        "why_2": [r[1] if len(r) > 1 else "" for r in reasons],
        "why_3": [r[2] if len(r) > 2 else "" for r in reasons],
        "hardship_next_month": y_te.values,
    }, index=X_te.index).sort_values("wellbeing_score")
    scores.to_csv(OUT / "customer_scores.csv", index=False)

    # Lift: how much hardship do we find by reaching out to the lowest-scored X% of customers?
    order = np.argsort(-p)
    caught = np.cumsum(y_te.values[order]) / y_te.sum()
    reach = {f"top_{k}pct": float(caught[int(len(p) * k / 100) - 1]) for k in (5, 10, 20, 30)}

    # Tier summary
    tier_tbl = (pd.DataFrame({"tier": tier, "y": y_te})
                .groupby("tier", observed=False)["y"].agg(["size", "mean"])
                .rename(columns={"size": "customers", "mean": "hardship_rate"}))

    # Fairness audit: protected attributes never enter the model, but we still check outcomes.
    flagged = tier.isin(["Reach out now", "Check in"])
    fairness = {}
    for col in ["sex", "age_band", "education"]:
        g = pd.DataFrame({"grp": p_te[col].astype(str).values, "flag": flagged.values, "y": y_te.values})
        rows = {}
        for name, d in g.groupby("grp"):
            if len(d) < 200:
                continue
            rows[name] = {
                "customers": int(len(d)),
                "flag_rate": float(d.flag.mean()),
                "actual_hardship_rate": float(d.y.mean()),
                # of the people who did hit hardship, what share did we reach out to first?
                "hardship_caught": float(d.loc[d.y == 1, "flag"].mean()),
                "auc": float(roc_auc_score(d.y, p[g.index[g.grp == name]])) if d.y.nunique() > 1 else None,
            }
        fairness[col] = rows

    metrics = {
        "dataset_rows": int(len(raw)),
        "behavioural_features": int(X.shape[1]),
        "test_rows": int(len(y_te)),
        "base_hardship_rate": float(y.mean()),
        "lgbm_cv_auc_mean": float(cv_auc.mean()),
        "lgbm_cv_auc_std": float(cv_auc.std()),
        "lgbm_test_auc": float(roc_auc_score(y_te, p)),
        "lgbm_test_pr_auc": float(average_precision_score(y_te, p)),
        "logreg_test_auc": float(roc_auc_score(y_te, base_p)),
        "logreg_test_pr_auc": float(average_precision_score(y_te, base_p)),
        "hardship_found_by_reach": reach,
        "tiers": {k: {"customers": int(v.customers), "hardship_rate": float(v.hardship_rate)}
                  for k, v in tier_tbl.iterrows()},
        "fairness": fairness,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    model.booster_.save_model(str(OUT / "model.txt"))

    # Keep the pieces the chart script needs
    pd.DataFrame({"p": p, "score": score.values, "tier": tier.astype(str).values, "y": y_te.values},
                 index=X_te.index).join(p_te).to_parquet(OUT / "test_predictions.parquet")
    print(json.dumps({k: v for k, v in metrics.items() if k != "fairness"}, indent=2))
    print(json.dumps(fairness, indent=2))


if __name__ == "__main__":
    main()
