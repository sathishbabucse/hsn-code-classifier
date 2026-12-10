"""
Build the training dataset for the HSN code classifier.

Each row = (product description text, 4-digit HSN heading).

Coverage (299 headings):
  * full chapters 72-76 and 81 (metals: steel, copper, nickel / Inconel, aluminium,
    titanium and other base metals) and 84, 85, 88, 90 (machinery, electrical,
    aircraft & spacecraft, instruments)
  * 21 selected headings for rocket / spacecraft materials: propellants and gases,
    resins, films, seals, adhesives, paints, pyro devices, carbon / glass / aramid fibre

Three sources of text are combined for every heading:

1. OFFICIAL HEADING TEXT  - the 4-digit heading description (WCO HS 2022 nomenclature,
                            which India's ITC-HS / Customs Tariff follows at 4 and 6 digits).
2. OFFICIAL SUBHEADINGS   - every 6-digit subheading description under that heading.
3. TRADE NAMES            - everyday product names (see trade_terms.py), turned into
                            invoice-style sentences with random but class-neutral modifiers
                            ("heavy duty", "for laboratory use", "qty 2 nos", "model X-200" ...).

The modifiers are shared by ALL headings, so they carry no information about the class;
the model has to learn from the product words themselves.

Run:  python src/build_dataset.py
Output: data/processed/hsn_dataset.csv  and  data/processed/hsn_headings.csv
"""

import random
import re
from pathlib import Path

import pandas as pd

from trade_terms import TRADE_TERMS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "wco_hs2022_all.csv"
OUT_DIR = ROOT / "data" / "processed"

CHAPTERS = ["72", "73", "74", "75", "76", "81", "84", "85", "88", "90"]
# Single headings from other chapters that matter for rocket and spacecraft building
EXTRA_HEADINGS = ["2710", "2804", "2811", "2825", "2829", "2928", "3208", "3506", "3601",
                  "3602", "3603", "3904", "3907", "3920", "3921", "3926", "4016", "5402",
                  "6815", "7019"]
CHAPTER_NAMES = {
    "27": "Mineral fuels, mineral oils",
    "28": "Inorganic chemicals",
    "29": "Organic chemicals",
    "32": "Paints, varnishes, coatings",
    "35": "Glues and adhesives",
    "36": "Explosives, propellants, pyrotechnic products",
    "39": "Plastics and articles thereof",
    "40": "Rubber and articles thereof",
    "54": "Man-made filaments (aramid, nylon)",
    "68": "Articles of stone, carbon fibre and graphite",
    "70": "Glass and glass fibre",
    "72": "Iron and steel",
    "73": "Articles of iron or steel",
    "74": "Copper and articles thereof",
    "75": "Nickel and articles thereof",
    "76": "Aluminium and articles thereof",
    "81": "Other base metals (titanium, tungsten, molybdenum, niobium ...)",
    "84": "Nuclear reactors, boilers, machinery and mechanical appliances",
    "85": "Electrical machinery and equipment, sound and TV apparatus",
    "88": "Aircraft, spacecraft and parts thereof",
    "90": "Optical, measuring, checking, medical and precision instruments",
}

SEED = 42
VARIANTS_PER_TERM = 8          # invoice-style sentences generated per trade name

# ---- Class-neutral vocabulary used to make sentences look like real invoice lines ----
ADJECTIVES = ["new", "industrial", "heavy duty", "compact", "high precision", "imported",
              "portable", "automatic", "digital", "stainless steel", "standard", "custom built",
              "high performance", "low power", "OEM", "refurbished", "lightweight", "modular"]
USES = ["for laboratory use", "for R&D", "for space programme", "for production line",
        "for testing", "for project use", "for plant maintenance", "for export order",
        "for integration", "for research centre", "for qualification testing", "as replacement"]
SPECS = ["model {m}", "part no {m}", "make {b}", "type {m}", "{n} nos", "qty {n} pcs",
         "sr no {m}", "{n} units", "as per PO {n}", "rev {r}", "{n} sets"]
BRANDS = ["ABC", "XYZ", "Acme", "Orion", "Delta", "Nova", "Apex", "Zenith", "Vega", "Sigma"]


def product_group(hsn4: str) -> str:
    """Six broad groups used for EDA plots and group-level confusion matrices."""
    ch = int(hsn4[:2])
    if ch < 72:
        return "Materials & chemicals"
    if ch <= 81:
        return "Metals"
    return {84: "Machinery (84)", 85: "Electrical (85)", 88: "Aircraft & spacecraft (88)",
            90: "Instruments (90)"}[ch]


GROUPS = ["Metals", "Materials & chemicals", "Machinery (84)", "Electrical (85)",
          "Aircraft & spacecraft (88)", "Instruments (90)"]


def _model_no(rng):
    return f"{rng.choice('ABCDEFGHKLMPRSTX')}{rng.choice('ABCDEFGHKLMPRSTX')}-{rng.randint(10, 9999)}"


def _typo(text, rng):
    """Introduce one realistic typo (swap two neighbouring letters) in a random word."""
    words = text.split()
    idx = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if not idx:
        return text
    i = rng.choice(idx)
    w = words[i]
    j = rng.randint(1, len(w) - 3)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def make_variant(term, rng):
    """Turn a trade name into one invoice-style line."""
    parts = []
    if rng.random() < 0.5:
        parts.append(rng.choice(ADJECTIVES))
    parts.append(term)
    if rng.random() < 0.4:
        parts.append(rng.choice(USES))
    if rng.random() < 0.5:
        spec = rng.choice(SPECS).format(m=_model_no(rng), b=rng.choice(BRANDS),
                                        n=rng.randint(1, 50), r=rng.choice("ABCD"))
        parts.append(spec)
    text = " ".join(parts)
    if rng.random() < 0.15:
        text = _typo(text, rng)
    if rng.random() < 0.3:
        text = text.upper()          # many ERP systems print descriptions in capitals
    return text


def clean_official(text):
    """Tidy official tariff wording: drop 'n.e.c.' and heading cross-references."""
    text = re.sub(r"\bn\.e\.c\.?", "", text)
    text = re.sub(r"(heading|item|subheading)s? no\.? [\d., or and]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ;,.")


def build():
    rng = random.Random(SEED)
    hs = pd.read_csv(RAW, dtype=str)
    hs = hs[hs["hscode"].str[:2].isin(CHAPTERS) | hs["hscode"].str[:4].isin(EXTRA_HEADINGS)]
    headings = hs[hs["level"] == "4"][["hscode", "description"]]
    subheadings = hs[hs["level"] == "6"][["hscode", "description"]]

    rows = []
    for code, desc in headings.itertuples(index=False):
        chapter = code[:2]
        # 1. Official heading text (whole, plus each clause separated by ';')
        rows.append((clean_official(desc), code, "official_heading", "heading"))
        for clause in desc.split(";"):
            c = clean_official(clause)
            if len(c.split()) >= 2:
                rows.append((c, code, "official_heading", "heading"))
        # 2. Official 6-digit subheading descriptions
        for sub_desc in subheadings[subheadings["hscode"].str[:4] == code]["description"]:
            rows.append((clean_official(sub_desc), code, "official_subheading", "sub"))
        # 3. Trade names + invoice-style variants
        for term in TRADE_TERMS[code]:
            rows.append((term, code, "trade_term", term))
            for _ in range(VARIANTS_PER_TERM):
                rows.append((make_variant(term, rng), code, "augmented", term))

    df = pd.DataFrame(rows, columns=["description", "hsn4", "source", "base_term"])
    df["chapter"] = df["hsn4"].str[:2]
    df["group"] = df["hsn4"].map(product_group)
    df = df[df["description"].str.len() > 2].drop_duplicates(subset=["description", "hsn4"])
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    heads = headings.rename(columns={"hscode": "hsn4", "description": "heading_description"})
    heads["chapter"] = heads["hsn4"].str[:2]
    heads["chapter_name"] = heads["chapter"].map(CHAPTER_NAMES)
    heads["group"] = heads["hsn4"].map(product_group)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "hsn_dataset.csv", index=False)
    heads.to_csv(OUT_DIR / "hsn_headings.csv", index=False)
    print(f"Saved {len(df):,} rows for {df['hsn4'].nunique()} headings -> {OUT_DIR}")
    return df


if __name__ == "__main__":
    build()
