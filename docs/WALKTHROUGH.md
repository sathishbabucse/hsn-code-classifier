# Step-by-step walkthrough (VS Code, Windows)

Read and run the project in this order. Each step says what the code does, why, and what to put on a slide.

## Step 0: Set up (once)

In VS Code, open the `hsn-code-classifier` folder, then open a terminal (Ctrl + `):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Press Ctrl+Shift+P, choose **Python: Select Interpreter**, then pick `.venv`. Also install the **Jupyter** and **Python** extensions if VS Code asks.

## Step 1: The problem (README.md, sections 1-2)

* **Problem:** every import or export needs an HSN code. The code decides duty, whether the item is allowed (DGFT policy) and which licences apply (SCOMET, BIS, PESO...). Today, classification is done by hand.
* **ML task:** supervised learning, **multi-class classification**. The input is a product description (text). The output is one of **299** 4-digit HSN headings.
* **Slide:** "Problem and why it matters", with the scope table from README §1.

## Step 2: Where the data comes from (`src/trade_terms.py`, `src/build_dataset.py`)

Open `src/build_dataset.py` and read the docstring at the top. Then run it:

```
python src/build_dataset.py
```

It prints `Saved 19,297 rows for 299 headings`. It combines three sources:

1. **Official tariff text** (`data/raw/wco_hs2022_all.csv`): the 4-digit heading and 6-digit subheading descriptions.
2. **Trade names** (`src/trade_terms.py`): what buyers actually write, such as "AA2219 plate", "star tracker" or "clamp band".
3. **Augmentation** (`make_variant()`): turns each trade name into about 8 invoice-style lines, e.g. "HEAVY DUTY BALL BEARNIG QTY 20 PCS". It adds neutral words, model numbers, capitals and typos. These extra words appear for every class, so they carry no information about the class.

The separate **test set** `data/raw/realworld_test.csv` has 316 hand-written invoice lines. It is never used for training.

**Slide:** "Data", with a table of the 3 sources plus the test set, and one example row of each.

## Step 3: EDA (`notebooks/01_eda.ipynb`)

Open it and click **Run All**. It takes about 15 seconds. It follows the EDA checklist from class:

| Section | What it shows | Slide-worthy result |
|---|---|---|
| 1-2 Shape, missing values | 19,297 rows, no missing values, no conflicting labels | one line |
| 3 Sources | bar chart of where the rows come from | `eda_sources.png` |
| 4-5 Length and outliers | descriptions are short (median about 5 words); the IQR outliers are long official texts, which are kept | `eda_length.png` |
| 6 Class balance | groups are imbalanced, so **macro F1** is used | `eda_balance.png` |
| 7 Top words per group | each group has its own vocabulary, so TF-IDF should work | `eda_top_words.png` |
| 8 TF-IDF preview | how a sentence becomes numbers | the "satellite ring interface" weights |
| 9 K-means (unsupervised) | clusters only partly match the groups, so supervised learning is needed | `eda_kmeans_vs_chapter.png` |

All charts are saved in `reports/figures/`.

## Step 4: Text to numbers (`src/features.py`)

* `clean_text()` lower-cases the text and removes model numbers and quantities ("QTY 20 PCS", "XE-8100").
* `make_vectorizer()` joins two **TF-IDF** vectorisers:
  * **word** 1-2 grams: "ball", "ball bearing"
  * **character** 3-5 grams: "bea", "bear", "earin". These make the model tolerant to typos.
* **Slide:** "Feature engineering", with the TF-IDF formula idea (frequent in this text, rare overall = important).

## Step 5: Models (`notebooks/02_model_training_and_evaluation.ipynb`)

Run All takes about **30 minutes**, mostly the RBF SVM, Bagging and cross-validation. For the presentation you can just open it and show the saved outputs.

| Section | What happens | Key result |
|---|---|---|
| 1 Train/test split | split **by trade name** (`GroupShuffleSplit`) so test names are never seen in training, which avoids leakage | 15,902 train / 3,395 test |
| 2 TF-IDF | fit on train only | about 45k features |
| 3 Compare 8 models | LogReg, Linear SVM, RBF SVM, Decision Tree (Gini / Entropy), Random Forest, Bagging, AdaBoost | table below + `model_comparison.png` |
| 4 Regularisation + 5-fold CV | try C = 0.01 to 10 with `GroupKFold`; small C under-fits | **best C = 1**, `cv_regularisation.png` |
| 4b Tree depth | a deeper tree fits train perfectly, which is over-fitting | `tree_depth.png` |
| 5 Error analysis | group-level confusion matrix, chapter 88 (spacecraft) report, list of wrong predictions | `confusion_group.png` |
| 6 Final model | Linear SVM + `CalibratedClassifierCV`, which turns scores into confidence % | 90.8% top-1, 98.4% top-3 |

**Model comparison** (trained on 80%; "real lines" = the 316-line test set):

| Model | Unseen-names acc | Real lines acc | Real lines top-3 | Fit time |
|---|---|---|---|---|
| Logistic Regression | 0.487 | **0.861** | **0.949** | 122 s |
| **Linear SVM** | **0.517** | 0.848 | 0.930 | **21 s** |
| SVM (RBF) | 0.409 | 0.845 | 0.911 | 247 s |
| Random Forest | 0.404 | 0.750 | 0.867 | 52 s |
| Bagging | 0.400 | 0.750 | 0.832 | 169 s |
| Decision Tree (Gini) | 0.372 | 0.665 | 0.668 | 49 s |
| Decision Tree (Entropy) | 0.240 | 0.576 | 0.579 | 32 s |
| AdaBoost | 0.091 | 0.320 | 0.437 | 156 s |

**Talking points:**

* Linear models win on sparse, high-dimensional text.
* The RBF kernel doesn't help and is about 12 times slower.
* A single tree over-fits; bagging and random forest reduce variance.
* AdaBoost struggles with 299 classes.
* Linear SVM was chosen because it is best on unseen names, about 6 times faster than LogReg and nearly as accurate on real lines.
* The confidence is meaningful: above 70% confidence, the model is right 92% of the time.
* Errors are mostly neighbouring headings (engine vs engine parts) or word ambiguity ("**liquid** apogee motor" was predicted as liquid gases).

## Step 6: The final model module (`src/model.py`)

* `build_pipeline()`: TF-IDF → LinearSVC (C = 1) → sigmoid calibration.
* `train_and_save()`: trains on all 19,297 rows and saves `models/hsn_model.joblib`. Run `python src/model.py` to retrain, which takes about 3 minutes.
* `predict_top_k()`: returns the top-3 codes with confidence.

## Step 7: Lookup layers, not ML (`src/policy.py`)

* `POLICY_RULES`: per heading, the ITC-HS import / export status, licences (SCOMET, PESO, BIS QCO, WPC, CDSCO, STE...) and notes.
* `estimate_duty()`: BCD = AV × BCD%, SWS = 10% × BCD, IGST = (AV + BCD + SWS) × IGST%.
* **Slide:** say clearly that this layer is rule-based and indicative, not machine learning.

## Step 8: The app (`app/streamlit_app.py`)

```
streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8501 with the worked example "satellite ring interface" already run:

* **Top-3:** 8807 (97%), 8802, 8445
* **Policy:** import Free; export subject to SCOMET Category 5
* **Duty on ₹10 lakh:** BCD 25,000 + SWS 2,500 + IGST 51,375 = ₹78,875 (7.89%)

**Demo ideas:** try "AA2219 aluminium alloy plate" (7606), "ammonium perchlorate" (2829), "quadcopter drone" (8806, import prohibited) and "star tracker" (9014).

## Suggested slide order (10-12 slides)

1. Title
2. Problem: HSN classification in procurement
3. Scope: 299 headings (metals, rocket materials, machinery, electrical, spacecraft, instruments)
4. Data: 3 sources, augmentation and the 316-line real test set
5. EDA: class balance, top words, K-means
6. Feature engineering: TF-IDF word + character
7. Leakage-safe split: group by trade name
8. Model comparison: table + chart
9. Regularisation and cross-validation: C curve, tree depth
10. Error analysis: confusion matrix, typical mistakes
11. Final model and app demo: worked example (top-3, policy, duty)
12. Limitations and next steps (synthetic data, 4-digit only, policy indicative, scale to 98 chapters)
