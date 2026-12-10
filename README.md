# HSN Code Classifier for Import / Export Procurement

> Type a product description the way it appears on an invoice or purchase order, get the **top-3 Indian HSN headings** with confidence, the **DGFT policy and licence checklist**, and an **import duty estimate**.

Course project · AI / ML · built only with techniques covered in class (TF-IDF, Logistic Regression, SVM linear and RBF kernel, Decision Tree, Random Forest, Bagging, AdaBoost, k-fold cross-validation, regularisation, K-means).

![App screenshot](docs/screenshots/01_ring_interface.png)

---

## 1. Problem

Every import and export shipment from India needs an **HSN code** (Harmonized System of Nomenclature, ITC-HS in DGFT terms) on the Bill of Entry or Shipping Bill. The code decides:

* the **customs duty** paid (BCD, SWS, IGST),
* whether the item is **Free, Restricted or Prohibited** under the DGFT ITC-HS schedule,
* which **licences** apply, e.g. SCOMET for dual-use aerospace items, WPC for radio equipment, BIS for electronics.

In a procurement team, classification is done by hand from the tariff book and broker advice. It is slow, and a wrong code means demurrage, penalties or a re-assessment. The language gap makes it hard: tariff text says *"Automatic data processing machines and units thereof"*, while the purchase order says *"laptop i7 16 GB"*.

**Goal:** a classifier that maps a free-text product description to the right **4-digit HSN heading**, and then looks up the trade-policy and duty information for it.

**Scope:** chapters most relevant to space, aerospace and engineering procurement:

| Chapter | Covers | Headings |
|---|---|---|
| 84 | Nuclear reactors, boilers, machinery, mechanical appliances, computers | 86 |
| 85 | Electrical machinery, electronics, telecom, batteries, semiconductors | 48 |
| 88 | Aircraft, **spacecraft (satellites), launch vehicles**, drones, parts | 6 |
| 90 | Optical, measuring, navigation, testing and medical instruments | 32 |
| **Total** | | **172 classes** |

The same pipeline scales to all 98 chapters by adding their headings and trade names (see §8).

## 2. Data

| Source | Rows | What it is |
|---|---|---|
| Official 4-digit heading text | 417 | HS 2022 heading descriptions (India's ITC-HS / Customs Tariff is identical at the 4 and 6-digit level), whole and split into clauses |
| Official 6-digit subheading text | 981 | Every subheading under those headings |
| Trade names | 1,298 | Everyday names written by hand for each heading from the HS Explanatory Notes and Indian trade usage, e.g. *laptop, star sensor, clamp band, TWT amplifier* ([`src/trade_terms.py`](src/trade_terms.py)) |
| Augmented invoice lines | 9,441 | Trade names turned into realistic invoice lines with neutral modifiers, model numbers, quantities, CAPITALS and typos, e.g. *"HEAVY DUTY BALL BEARNIG QTY 20 PCS"* |
| **Training data total** | **12,137** | [`data/processed/hsn_dataset.csv`](data/processed/hsn_dataset.csv) |
| **Real-world test set** | **205** | Hand-written PO and invoice lines, 102 headings, many from space procurement. **Never used for training or tuning.** ([`data/raw/realworld_test.csv`](data/raw/realworld_test.csv)) |

Official nomenclature file: [datasets/harmonized-system](https://github.com/datasets/harmonized-system) (WCO HS 2022), stored as `data/raw/wco_hs2022_all.csv`.
Rebuild the dataset with `python src/build_dataset.py`.

## 3. Approach

```
 product description ──► clean text ──► TF-IDF (word 1-2 grams + char 3-5 grams) ──► Linear SVM ──► calibrated top-3
                                                                                               │
                                                     rule-based lookup (not ML) ◄──────────────┘
                                                     • DGFT import / export policy, licences, documents
                                                     • duty = BCD + SWS (10% of BCD) + IGST
```

**Notebook 1 · EDA** ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)): shape, missing values, duplicates, text-length distribution, IQR outliers, class balance, top words per chapter, a TF-IDF preview, and **K-means** clustering (elbow plot; clusters vs true chapters).

**Notebook 2 · Models** ([`notebooks/02_model_training_and_evaluation.ipynb`](notebooks/02_model_training_and_evaluation.ipynb)):

1. **Leakage-safe split.** Train and test are split *by trade name* (`GroupShuffleSplit`), so test product names were never seen in training.
2. **Text to numbers:** word + character TF-IDF (character n-grams handle typos and plurals). No embeddings or deep learning.
3. **Eight models compared:** Logistic Regression (baseline), Linear SVM, RBF-kernel SVM, Decision Tree (Gini and Entropy), Random Forest, Bagging, AdaBoost.
4. **Metrics:** accuracy, macro precision, recall and F1 (172 imbalanced classes), top-3 accuracy, chapter-level and chapter-88 confusion matrices.
5. **Regularisation and 5-fold cross-validation:** choose SVM `C` with `GroupKFold`; tree `max_depth` sweep to show over-fitting.
6. **Final model:** Linear SVM + `CalibratedClassifierCV` (Platt / sigmoid scaling) to turn SVM scores into confidence percentages.

## 4. Results

### Model comparison
Trained on 80% of the data. "Unseen-names test" holds trade names never seen in training (deliberately hard). "Real invoice lines" is the separate 205-line set.

| Model | Train acc | Unseen-names test acc | Macro F1 | Unseen-names top-3 | **Real lines acc** | **Real lines top-3** | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.999 | 0.500 | 0.500 | 0.702 | **0.834** | 0.922 | 32 |
| **Linear SVM** | 0.999 | **0.562** | **0.553** | **0.747** | 0.820 | **0.922** | 7 |
| SVM (RBF kernel) | 0.999 | 0.435 | 0.494 | 0.557 | 0.795 | 0.902 | 78 |
| Random Forest | 0.999 | 0.430 | 0.435 | 0.627 | 0.746 | 0.873 | 16 |
| Bagging (trees) | 0.998 | 0.429 | 0.429 | 0.564 | 0.717 | 0.839 | 87 |
| Decision Tree (Gini) | 0.999 | 0.388 | 0.362 | 0.400 | 0.678 | 0.683 | 16 |
| Decision Tree (Entropy) | 0.999 | 0.250 | 0.250 | 0.260 | 0.537 | 0.541 | 11 |
| AdaBoost (trees) | 0.253 | 0.105 | 0.171 | 0.186 | 0.224 | 0.385 | 62 |

![Model comparison](reports/figures/model_comparison.png)

**What it shows**

* **Linear models win** on sparse, high-dimensional TF-IDF text. Linear SVM is best on unseen names and is the fastest. Logistic Regression is a close second.
* **The RBF kernel does not help:** text classes are already close to linearly separable, and the kernel is ten times slower.
* **A single tree over-fits** (train 99.9%, test 39%). **Bagging and Random Forest** reduce variance and do better, as covered in class, but still trail the linear models.
* **AdaBoost is weakest** with 172 classes: each weak learner separates only a few classes.

### Regularisation (5-fold GroupKFold CV, Linear SVM)
![CV](reports/figures/cv_regularisation.png)

Small `C` (strong regularisation) under-fits. CV accuracy levels off from `C = 1` to `C = 10`, and the final model uses `C = 10`.

### Final model
Linear SVM (C = 10) with calibrated probabilities:

| Evaluation | Top-1 accuracy | Top-3 accuracy |
|---|---|---|
| Unseen-names test (trained on 80%) | 0.541 | 0.738 |
| Real invoice lines (trained on 80%) | 0.810 | 0.922 |
| **Real invoice lines, final model trained on all data (used in the app)** | **0.912** | **0.976** |

Chapter-level accuracy on real invoice lines is about 91%. The confidence score is meaningful: when the model is more than 70% confident it is right 89% of the time, and below 40% confidence only 22%. The app warns the user in that case.

![Confusion matrix by chapter](reports/figures/confusion_chapter.png)

**Typical errors** are between neighbouring headings that are hard even for people: engine vs engine parts (8408 / 8409), relay vs electromagnet (8536 / 8505), laser vs laser diode (9013 / 8541). Some come from word ambiguity: *"4G LTE router"* lands on wood-working routers (8465), a known limit of bag-of-words models. This is why the app shows the **top-3** and leaves the final call to the user or customs broker.

## 5. The app

```bash
streamlit run app/streamlit_app.py
```

1. **Predict:** top-3 headings with confidence, plus a warning when confidence is low.
2. **Policy lookup (rule-based):** ITC-HS import and export status, licences and approvals (SCOMET Cat 5 / 8, WPC ETA, BIS CRS, CDSCO, AERB, DGCA, IMS for laptops, drone import prohibition), and standard import and export documents. See [`src/policy.py`](src/policy.py).
3. **Duty estimate:** enter the assessable value. BCD = AV × BCD%, SWS = 10% × BCD, IGST = (AV + BCD + SWS) × IGST%. Default rates are indicative for the heading and can be edited.

| Drone: import prohibited (DGFT Notification 54/2015-20) | Gyroscope: SCOMET for export |
|---|---|
| ![](docs/screenshots/02_drone_policy.png) | ![](docs/screenshots/03_gyroscope.png) |

## 6. How to run

```bash
git clone https://github.com/<your-username>/hsn-code-classifier.git
cd hsn-code-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/build_dataset.py        # optional: rebuild data/processed/*.csv
python src/model.py                # train the final model -> models/hsn_model.joblib (~30 s)
jupyter notebook notebooks/        # EDA and model notebooks (notebook 2 takes ~10 min)
streamlit run app/streamlit_app.py # the app (trains the model on first run if missing)
```

Tested with Python 3.13, scikit-learn 1.7, pandas 3.0 and Streamlit 1.68.

## 7. Project structure

```
hsn-code-classifier/
├── app/streamlit_app.py          # Streamlit UI
├── data/
│   ├── raw/wco_hs2022_all.csv    # official HS 2022 nomenclature
│   ├── raw/realworld_test.csv    # 205 hand-written invoice lines (test only)
│   └── processed/                # generated training set + heading list
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_training_and_evaluation.ipynb
├── reports/                      # model comparison tables + figures
├── src/
│   ├── trade_terms.py            # everyday product names per heading
│   ├── build_dataset.py          # official text + trade names -> training data
│   ├── features.py               # text cleaning + TF-IDF
│   ├── model.py                  # final pipeline: train / save / load / top-3
│   └── policy.py                 # DGFT policy, licences, documents, duty calculator
└── requirements.txt
```

## 8. Limitations and next steps

* **Synthetic training data.** It is built from tariff text and augmented trade names, not real shipment history. The 205-line real-world test set checks that the model generalises. Real Bills of Entry from an ERP would be the next data source.
* **4-digit level only.** The 8-digit tariff item (and its exact duty and policy) needs details such as material, rating and end use. A second-stage classifier per heading could add this.
* **Bag-of-words limits.** Word order and context are ignored ("router"). Within the course scope, more trade names per heading is the fix.
* **Policy and duty are indicative.** They are fixed per 8-digit item and change by notification, so always confirm on the DGFT ITC-HS schedule, CBIC tariff and ICEGATE. Space-programme imports may qualify for concessional duty (Notification 50/2017-Customs) with a Department of Space certificate.
* **Scaling to all 98 chapters:** add chapters to `CHAPTERS` in `build_dataset.py` and trade names in `trade_terms.py`, then retrain. Nothing else changes.

## Disclaimer
Course project for learning purposes. HSN classification is legally decided by Customs; use this tool as decision support, not as a ruling.
