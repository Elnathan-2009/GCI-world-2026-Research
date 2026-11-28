# GCI-world-2026-Research
# GCI World 2026 Final Assignment — Proof of Concept (Company A)

## Overview
Proof-of-concept (PoC) data analysis and machine learning business proposal for **Company A** (anonymous telecommunications dataset), focused on predicting 31–60 day subscriber churn (`churn`) and outlining a proactive retention workflow.

## Dataset & Exploratory Data Analysis (EDA)
* **Merged Dataset:** `Client.csv` and `Record.csv` joined on `Customer_ID` (`100,000` records × `100` columns).
* **Churn Balance:** ~`49.56%` churn (`1`) vs. ~`50.44%` non-churn (`0`).
* **Key Findings:**
  * **Equipment age (`eqpdays`):** Higher mean age for churners (`421.09` days) than non-churners (`363.28` days).
  * **Monthly usage (`mou_Mean`):** Lower mean minutes for churners (`483.31` min) than non-churners (`543.21` min).
  * **Customer care contact (`custcare_Mean`):** Lower mean support calls for churners (`1.60`) than non-churners (`1.98`), pointing to silent disengagement and aging devices rather than high support call volume alone.

![EDA Churn Chart](eda_churn.png)

## Model Comparison (`ROC-AUC`)
* **`HistGradientBoostingClassifier`:** Validation **ROC-AUC = `0.6904`** (captures non-linear feature interactions and thresholds).
* **`LogisticRegression`:** Validation **ROC-AUC = `0.6297`** (linear baseline; outperformed by `+0.0607` ROC-AUC).

## Business Proposal Summary
* **Proposed Solution:** Deploy a proactive 31–60 day churn-risk scoring workflow that flags high-risk, silently disengaging subscribers—especially those with aging equipment (`eqpdays`) and declining usage (`mou_Mean`)—for targeted retention touchpoints, device-upgrade or plan-fit options, and service check-ins.
* **Quantified Impact & Assumptions:** Uses model risk ranking (`0.6904` ROC-AUC) to prioritize outreach toward higher-risk cohorts rather than blanket discounts, with expected retention lift, retained monthly revenue (`rev_Mean`), and rollout risks/assumptions detailed in `Omnicampus_Elnathan.pdf`.

## How to Run
1. Open `Omnicampus_Elnathan.ipynb` in **Google Colab** and mount Google Drive.
2. Place `Client.csv` and `Record.csv` in your local/Drive project folder (do not commit raw CSV files to GitHub).
3. Run the cells sequentially to reproduce the merged dataset (`100,000 × 100`), EDA summary statistics and `eda_churn.png`, and validation `ROC-AUC` scores for `HistGradientBoostingClassifier` and `LogisticRegression`.

## Repository Contents
* `Omnicampus_Elnathan.ipynb` — Data merging, EDA outputs, model training/evaluation, and summary notes.
* `Omnicampus_Elnathan.pdf` — Presentation deck covering market/business context, EDA & modeling results, AI service proposal, quantified impact, and references.
* `eda_churn.png` — EDA comparison chart of monthly revenue and customer care calls by churn.
* `LICENSE` — MIT License for repository code and original materials.

> **Data Privacy Note:** Raw dataset files (`Client.csv`, `Record.csv`) are excluded from this repository to protect data privacy and access constraints.
