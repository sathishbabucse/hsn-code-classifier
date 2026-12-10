"""
HSN Code Classifier - Streamlit app

    streamlit run app/streamlit_app.py

1. Type a product description  ->  ML model suggests the top-3 4-digit HSN headings.
2. Pick one                    ->  rule-based lookup shows DGFT policy, licences, documents.
3. Enter assessable value      ->  indicative import duty (BCD + SWS + IGST).
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import model as hsn_model          # noqa: E402
import policy                      # noqa: E402

st.set_page_config(page_title="HSN Code Classifier", page_icon="📦", layout="wide")


@st.cache_resource(show_spinner="Loading model (first run trains it, about 30 seconds)...")
def get_model():
    return hsn_model.load_model()


@st.cache_data
def get_headings():
    return hsn_model.load_headings()


model = get_model()
headings = get_headings()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About")
    st.write(
        "Predicts the **4-digit HSN heading** for a product description across **299 headings**: "
        "metals (**72-76, 81**: steel, copper, Inconel, aluminium, titanium), machinery (**84**), "
        "electrical (**85**), aircraft & spacecraft (**88**), instruments (**90**), plus rocket "
        "materials such as carbon fibre, resins, seals, propellants and pyro devices."
    )
    st.write("Model: TF-IDF (word + character) → Linear SVM with calibrated probabilities.")
    st.caption(
        "Decision-support tool for a course project. Final classification is decided by "
        "Customs; policy and duty shown are indicative heading-level summaries."
    )
    st.subheader("Try an example")
    examples = ["satellite ring interface", "Li-ion battery pack 28V for spacecraft",
                "fibre optic gyroscope", "quadcopter drone with camera",
                "vacuum circuit breaker 33 kV", "5 axis CNC machining centre",
                "helium leak detector", "aluminium alloy AA2219 plate",
                "Ti-6Al-4V titanium bar", "ammonium perchlorate oxidiser",
                "laptop 16GB RAM 512GB SSD"]
    for ex in examples:
        if st.button(ex, width="stretch"):
            st.session_state["query"] = ex

# ---------------------------------------------------------------- step 1: predict
st.title("📦 HSN Code Classifier")
st.write("Describe the product as it would appear on an invoice or purchase order.")

if "query" not in st.session_state:
    st.session_state["query"] = "satellite ring interface"     # worked example shown on first load

query = st.text_input("Product description", key="query",
                      placeholder="e.g. satellite ring interface for separation system")

if not query.strip():
    st.info("Enter a description, or pick an example from the sidebar.")
    st.stop()

top3 = hsn_model.predict_top_k(model, query, k=3)

st.subheader("Top-3 suggested HSN headings")
cols = st.columns(3)
for col, (rank, t) in zip(cols, enumerate(top3, start=1)):
    h = headings.loc[t["hsn4"]]
    with col:
        st.caption(f"#{rank} · Chapter {h['chapter']} · {h['group']}")
        st.markdown(f"## {t['hsn4']}")
        st.markdown(f"**{t['confidence']:.0%} confidence**")
        st.caption(h["heading_description"])
        st.progress(min(t["confidence"], 1.0))

if top3[0]["confidence"] < 0.4:
    st.warning("Low confidence: add more detail (what it is, material, function, where it is used).")

options = [f"{t['hsn4']} – {headings.loc[t['hsn4'], 'heading_description'][:80]}" for t in top3]
choice = st.radio("Select the heading to check policy and duty", options, index=0)
hsn4 = choice.split(" – ")[0]

st.divider()
left, right = st.columns(2)

# ---------------------------------------------------------------- step 2: policy lookup
with left:
    st.subheader(f"📋 Trade policy for {hsn4}")
    p = policy.get_policy(hsn4)
    st.markdown(f"**Import policy (ITC-HS):** {p['import_policy']}")
    st.markdown(f"**Export policy:** {p['export_policy']}")
    st.markdown("**Licences / approvals**")
    for item in p["licences"]:
        st.markdown(f"- {item}")
    if p["notes"]:
        st.markdown("**Notes**")
        for item in p["notes"]:
            st.markdown(f"- {item}")
    with st.expander("Standard clearance documents"):
        c1, c2 = st.columns(2)
        c1.markdown("**Import**\n" + "\n".join(f"- {d}" for d in p["import_documents"]))
        c2.markdown("**Export**\n" + "\n".join(f"- {d}" for d in p["export_documents"]))
    st.caption("Indicative heading-level summary. Confirm on the DGFT ITC-HS schedule and current notifications.")

# ---------------------------------------------------------------- step 3: duty estimate
with right:
    st.subheader("💰 Import duty estimate")
    rates = policy.default_rates(hsn4)
    av = st.number_input("Assessable value (INR, CIF value converted at Customs exchange rate)",
                         min_value=0.0, value=1_000_000.0, step=10_000.0, format="%.2f")
    r1, r2, r3 = st.columns(3)
    bcd = r1.number_input("BCD %", 0.0, 150.0, float(rates["bcd"]), 0.5, key=f"bcd_{hsn4}")
    sws = r2.number_input("SWS % of BCD", 0.0, 100.0, float(rates["sws"]), 1.0, key=f"sws_{hsn4}")
    igst = r3.number_input("IGST %", 0.0, 40.0, float(rates["igst"]), 1.0, key=f"igst_{hsn4}")
    d = policy.estimate_duty(av, bcd, igst, sws)
    table = pd.DataFrame({
        "Component": ["Assessable value (AV)", f"Basic Customs Duty ({bcd}% of AV)",
                      f"Social Welfare Surcharge ({sws}% of BCD)",
                      f"IGST ({igst}% of AV + BCD + SWS)", "Total duty", "Landed cost"],
        "Amount (INR)": [d["assessable_value"], d["bcd"], d["sws"], d["igst"],
                         d["total_duty"], d["landed_cost"]],
    })
    st.dataframe(table.style.format({"Amount (INR)": "{:,.2f}"}), hide_index=True,
                 width="stretch")
    st.metric("Effective duty rate", f"{d['effective_rate_pct']}%")
    st.caption(
        "ESTIMATE ONLY. Default rates are indicative for the heading; actual rates depend on the "
        "8-digit tariff item and any exemption notification. IGST is usually claimable as input tax credit."
    )
