# Customer Wellbeing Signals

A propensity model that reads a customer's own banking behaviour and flags, early and gently, who is drifting toward financial hardship, so a care team can reach out before a missed payment becomes a crisis.

The point is not to chase defaults. It is to find the customer who needs a hand while there is still time to offer one.

![Wellbeing score turned into care tiers](figures/01_wellbeing_tiers.png)

## The idea

Most risk models answer "who will default". This one is built around a softer, more useful question: **who is quietly struggling, and would a timely, human check-in change their year?**

Every customer gets a **wellbeing score from 0 to 100** (100 = financially comfortable). The score sorts them into four care tiers, each with a suggested action:

| Tier | Suggested care |
|------|----------------|
| Reach out now | Personal call from a hardship specialist, offer a repayment pause or plan |
| Check in | Friendly check-in, flexible due dates, budgeting support |
| Keep an eye | Helpful money-tips content, reminders on request |
| Doing okay | No intervention |

And because care only helps if it reaches the right people, the model is scored on exactly that: reaching out to the **lowest-scored 20% of customers surfaces ~51% of everyone heading into hardship** next month, versus 20% if you reached out at random.

![Reach curve](figures/02_reach_curve.png)

## Behaviour, not a snapshot

A single late month tells you little. Financial stress shows up in *movement*: balances creeping toward the limit, repayments covering less of each bill month after month, a first missed payment after a long clean streak. So the model is fed **24 engineered behavioural features** built from six months of each customer's repayment status, statement balances and payment amounts, every one designed to capture a direction, a pattern or a change in habit:

- repayment trajectory: months behind, longest delay, a late streak, whether repayments are slipping later over time, a **first-ever slip in the last two months**
- repayment coverage: how much of each bill actually gets repaid, and whether that share is **dropping** versus earlier months
- credit pressure: utilisation now, its trend, months spent above 90% of the limit, shrinking headroom
- stability: repayment volatility, a recent payment shock, balance growth and how many months in a row it has climbed

![What drives the score](figures/03_what_drives_the_score.png)

Each customer's score comes with the **top three plain-English reasons** behind it (via SHAP), so an outreach team sees *why* someone surfaced, not just a number. Here is one flagged customer's six months, the kind of story the score is built to catch early:

![One customer's story](figures/04_one_customer_story.png)

## Care has to be fair

Age, sex, education and marital status are **deliberately excluded** from the model. It learns from behaviour alone. The outcome is still audited across those groups, and the share of at-risk customers reached in time holds steady across sex, age band and education.

![Fairness audit](figures/05_fairness_audit.png)

## Results

| Metric | Model | Logistic baseline |
|--------|-------|-------------------|
| Test ROC-AUC | **0.78** | 0.75 |
| Test PR-AUC | **0.55** | 0.51 |
| 5-fold CV AUC | 0.787 ± 0.009 | |

Gradient-boosted trees (LightGBM), kept small and regularised, on a 70/30 split. Hardship base rate is 22%.

## Run it

```bash
pip install -r requirements.txt
python src/train.py        # scores customers, writes outputs/
python src/visualise.py    # renders figures/ from those outputs
```

## Structure

```
src/features.py    behavioural feature engineering (the interesting part)
src/train.py       model, scoring, care tiers, fairness audit
src/visualise.py   all five figures, pure matplotlib
outputs/           metrics.json, per-customer scores + reasons, saved model
figures/           the charts above
```

## Data

[UCI "Default of Credit Card Clients"](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — 30,000 real credit-card customers, six monthly snapshots each, released CC0. Also mirrored on [Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset). It is a card-default dataset; "financial hardship next month" here is the dataset's default-payment outcome, reframed around care rather than collection.

## A note on the data

This is a personal portfolio project built entirely on a **public, open dataset**. It uses no proprietary, internal, or customer data from any employer, past or present, and is not affiliated with or representative of any organisation. All figures are generated in matplotlib from the code in this repo.
