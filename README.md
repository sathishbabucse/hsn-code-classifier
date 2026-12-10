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

**Scope:** what a space, aerospace and engineering procurement team buys, from raw metal to finished satellite:

| Group | Chapters / headings | Examples | Headings |
|---|---|---|---|
| Metals | 72 iron & steel, 73 steel articles, 74 copper, 75 nickel, 76 aluminium, 81 titanium & other base metals | AA2219 plate, maraging steel, Inconel 718 bar, Ti-6Al-4V, fasteners, gas bottles | 107 |
| Rocket materials & chemicals | 2710, 2804, 2811, 2825, 2829, 2928, 3208, 3506, 3601-3603, 3904, 3907, 3920, 3921, 3926, 4016, 5402, 6815, 7019 | kerosene, LOX, N2O4, hydrazine, UDMH, ammonium perchlorate, epoxy, Kapton, O-rings, carbon fibre, pyro igniters | 20 |
| Machinery | 84 | pumps, valves, bearings, CNC machines, computers | 86 |
| Electrical & electronics | 85 | solar cells, batteries, FPGAs, transmitters, antennas | 48 |
| Aircraft & spacecraft | 88 | **satellites and launch vehicles (8802), satellite and rocket parts (8807)**, drones | 6 |
| Instruments | 90 | star trackers, gyroscopes, test and measuring equipment | 32 |
| **Total** | | | **299 classes** |

The project started with 4 chapters (172 headings) and grew to 299 by only adding data, so the same pipeline scales to all 98 chapters (see §9).

## 2. Data

| Source | Rows | What it is |
|---|---|---|
| Official 4-digit heading text | 680 | HS 2022 heading descriptions (India's ITC-HS / Customs Tariff is identical at the 4 and 6-digit level), whole and split into clauses |
| Official 6-digit subheading text | 1,563 | Every subheading under those headings |
| Trade names | 2,073 | Everyday names written by hand for each heading from the HS Explanatory Notes and Indian trade usage, e.g. *laptop, star sensor, clamp band, AA2219 plate, Inconel bar, ammonium perchlorate* ([`src/trade_terms.py`](src/trade_terms.py)) |
| Augmented invoice lines | 14,981 | Trade names turned into realistic invoice lines with neutral modifiers, model numbers, quantities, CAPITALS and typos, e.g. *"HEAVY DUTY BALL BEARNIG QTY 20 PCS"* |
| **Training data total** | **19,297** | [`data/processed/hsn_dataset.csv`](data/processed/hsn_dataset.csv) |
| **Real-world test set** | **316** | Hand-written PO and invoice lines, 175 headings, many from satellite and launch-vehicle procurement (structures, propulsion, avionics, metals, propellants). **Never used for training or tuning.** ([`data/raw/realworld_test.csv`](data/raw/realworld_test.csv)) |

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

1. **Leakage-safe split.** Train and test are split *by trade name* (`GroupShuffleSplit`), so test product names were never seen in training. The official tariff text always stays in training.
2. **Text to numbers:** word + character TF-IDF (character n-grams handle typos and plurals). No embeddings or deep learning.
3. **Eight models compared:** Logistic Regression (baseline), Linear SVM, RBF-kernel SVM, Decision Tree (Gini and Entropy), Random Forest, Bagging, AdaBoost.
4. **Metrics:** accuracy, macro precision, recall and F1 (299 imbalanced classes), top-3 accuracy, product-group and chapter-88 confusion matrices.
5. **Regularisation and 5-fold cross-validation:** choose SVM `C` with `GroupKFold`; tree `max_depth` sweep to show over-fitting.
6. **Final model:** Linear SVM + `CalibratedClassifierCV` (Platt / sigmoid scaling) to turn SVM scores into confidence percentages.

## 4. Results

### Model comparison
Trained on 80% of the data. "Unseen-names test" holds trade names never seen in training (deliberately hard). "Real invoice lines" is the separate 316-line set.

| Model | Train acc | Unseen-names test acc | Macro F1 | Unseen-names top-3 | Real lines acc | Real lines top-3 | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.998 | 0.487 | 0.405 | 0.686 | **0.861** | **0.949** | 122 |
| **Linear SVM** | 0.998 | **0.517** | **0.419** | **0.721** | 0.848 | 0.930 | 21 |
| SVM (RBF kernel) | 0.998 | 0.409 | 0.365 | 0.530 | 0.845 | 0.911 | 247 |
| Random Forest | 0.997 | 0.404 | 0.321 | 0.601 | 0.750 | 0.867 | 52 |
| Bagging (trees) | 0.994 | 0.400 | 0.320 | 0.540 | 0.750 | 0.832 | 169 |
| Decision Tree (Gini) | 0.997 | 0.372 | 0.296 | 0.382 | 0.665 | 0.668 | 49 |
| Decision Tree (Entropy) | 0.997 | 0.240 | 0.177 | 0.251 | 0.576 | 0.579 | 32 |
| AdaBoost (trees) | 0.303 | 0.091 | 0.087 | 0.164 | 0.320 | 0.437 | 156 |

![Model comparison](reports/figures/model_comparison.png)

**What it shows**

* **Linear models win** on sparse, high-dimensional TF-IDF text. Linear SVM is best on unseen names and about 6× faster than Logistic Regression, which is marginally better on real invoice lines.
* **The RBF kernel does not help:** text classes are already close to linearly separable, and the kernel is about 12× slower.
* **A single tree over-fits** (train 99.7%, test 37%). **Bagging and Random Forest** reduce variance and do better, as covered in class, but still trail the linear models.
* **AdaBoost is weakest** with 299 classes: each weak learner separates only a few classes.

### Regularisation (5-fold GroupKFold CV, Linear SVM)
![CV](reports/figures/cv_regularisation.png)

Small `C` (strong regularisation) under-fits. CV accuracy peaks at `C = 1`, and the final model uses that value.

### Final model
Linear SVM (C = 1) with calibrated probabilities:

| Evaluation | Top-1 accuracy | Top-3 accuracy |
|---|---|---|
| Unseen-names test (trained on 80%) | 0.499 | 0.699 |
| Real invoice lines (trained on 80%) | 0.842 | 0.934 |
| **Real invoice lines, final model trained on all data (used in the app)** | **0.908** | **0.984** |

Accuracy at product-group level (metals, materials, machinery, electrical, aircraft and spacecraft, instruments) on real invoice lines is about 94%. The confidence score is meaningful: when the model is more than 70% confident it is right 92% of the time, and below 40% confidence only 20%. The app warns the user in that case.

![Confusion matrix by product group](reports/figures/confusion_group.png)

**Typical errors** are between neighbouring headings that are hard even for people: engine vs engine parts (8408 / 8409), relay vs electromagnet (8536 / 8505), laser vs laser diode (9013 / 8541). Some come from word ambiguity. *"**Liquid** apogee motor"* goes to liquid gases (2804), and *"**hydrazine** thruster"* goes to hydrazine (2825). A bag-of-words model sees the material word, not that the phrase describes an engine. This is why the app shows the **top-3** and leaves the final call to the user or customs broker.

## 5. Worked example: "satellite ring interface"

This is the app's default example, run end to end. The model's answer comes first, then the two lookup layers.

**Step 1, prediction (ML):**

| Rank | HSN heading | Confidence | Heading text |
|---|---|---|---|
| 1 | **8807** | **97%** | Parts of goods of heading 8801, 8802 or 8806 (aircraft, spacecraft, drones) |
| 2 | 8802 | <1% | Aircraft; spacecraft (including satellites) and launch vehicles |
| 3 | 8445 | <1% | Textile spinning / winding machines (the "ring" frame word) |

**Step 2, trade policy (lookup) for 8807:** import is Free. Export is Free, subject to SCOMET. A SCOMET licence from DGFT is likely needed for export, because this is Category 5, aerospace systems and specially designed components, with an End-User Certificate. Aircraft parts also need an airworthiness release certificate. Space-programme imports may qualify for concessional duty under Notification 50/2017-Customs with a Department of Space certificate. The app also lists the standard import and export documents (Bill of Entry, invoice, packing list, AWB / B/L, IEC, ...).

**Step 3, duty estimate (lookup) for an assessable value of ₹10,00,000:**

| Component | Rate | Amount (₹) |
|---|---|---|
| Basic Customs Duty | 2.5% of AV | 25,000 |
| Social Welfare Surcharge | 10% of BCD | 2,500 |
| IGST | 5% of (AV + BCD + SWS) | 51,375 |
| **Total duty** | **7.89% effective** | **78,875** |
| Landed cost | | 10,78,875 |

Other examples from the sidebar: *AA2219 aluminium alloy plate* gives 7606 (95%), *Inconel 718 bar* gives 7505 (95%), *carbon fibre prepreg* gives 6815 (97%), *ammonium perchlorate* gives 2829 (97%), and *star sensor* gives 9014 (97%).

## 6. The app

```bash
streamlit run app/streamlit_app.py
```

1. **Predict:** top-3 headings with confidence, plus a warning when confidence is low. The app opens with the worked example above already run.
2. **Policy lookup (rule-based):** ITC-HS import and export status, licences and approvals (SCOMET for aerospace items, materials and propellants; PESO explosives licence for pyro devices; STE canalisation for kerosene; BIS QCOs for steel and aluminium; PSIC for metal scrap; WPC ETA; BIS CRS; CDSCO; AERB; DGCA; IMS for laptops; the drone import prohibition), and standard import and export documents. See [`src/policy.py`](src/policy.py).
3. **Duty estimate:** enter the assessable value. BCD = AV × BCD%, SWS = 10% × BCD, IGST = (AV + BCD + SWS) × IGST%. Default rates are indicative for the heading and can be edited.

| Drone: import prohibited (DGFT Notification 54/2015-20) | Gyroscope: SCOMET for export |
|---|---|
| ![](docs/screenshots/02_drone_policy.png) | ![](docs/screenshots/03_gyroscope.png) |

| Aluminium alloy plate: BIS QCO, SCOMET for listed alloys | Ammonium perchlorate: propellant, SCOMET and dangerous goods |
|---|---|
| ![](docs/screenshots/04_aluminium_alloy.png) | ![](docs/screenshots/05_propellant.png) |

## 7. How to run

```bash
git clone https://github.com/sathishbabucse/hsn-code-classifier.git
cd hsn-code-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/build_dataset.py        # optional: rebuild data/processed/*.csv
python src/model.py                # optional: retrain the final model -> models/hsn_model.joblib (~3 min)
jupyter notebook notebooks/        # EDA and model notebooks (notebook 2 takes ~30 min)
streamlit run app/streamlit_app.py # the app (uses the saved model in models/)
```

Tested with Python 3.13, scikit-learn 1.7, pandas 3.0 and Streamlit 1.68.

## 8. Project structure

```
hsn-code-classifier/
├── app/streamlit_app.py          # Streamlit UI
├── data/
│   ├── raw/wco_hs2022_all.csv    # official HS 2022 nomenclature
│   ├── raw/realworld_test.csv    # 316 hand-written invoice lines (test only)
│   └── processed/                # generated training set + heading list
├── models/hsn_model.joblib       # trained final model (scikit-learn 1.7.2)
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

## 9. Limitations and next steps

* **Synthetic training data.** It is built from tariff text and augmented trade names, not real shipment history. The 316-line real-world test set checks that the model generalises. Real Bills of Entry from an ERP would be the next data source.
* **4-digit level only.** The 8-digit tariff item (and its exact duty and policy) needs details such as material, rating and end use. A second-stage classifier per heading could add this.
* **Bag-of-words limits.** Word order and context are ignored ("router"). Within the course scope, more trade names per heading is the fix.
* **Policy and duty are indicative.** They are fixed per 8-digit item and change by notification, so always confirm on the DGFT ITC-HS schedule, CBIC tariff and ICEGATE. Space-programme imports may qualify for concessional duty (Notification 50/2017-Customs) with a Department of Space certificate.
* **Scaling to all 98 chapters:** add chapters to `CHAPTERS` (or single headings to `EXTRA_HEADINGS`) in `build_dataset.py` and trade names in `trade_terms.py`, then retrain. Nothing else changes. This is how the project grew from 172 to 299 headings.

## Disclaimer
Course project for learning purposes. HSN classification is legally decided by Customs; use this tool as decision support, not as a ruling.
