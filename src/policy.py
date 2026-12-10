"""
Rule-based (NOT machine learning) lookup layers shown next to the predicted HSN heading.

1. Trade policy  : DGFT ITC-HS import / export policy status, licences and approvals
                   (incl. SCOMET for dual-use aerospace items) and clearance documents.
2. Duty estimate : Basic Customs Duty (BCD) + Social Welfare Surcharge (SWS, 10% of BCD)
                   + IGST on (assessable value + BCD + SWS).

IMPORTANT: Policy and duty in India are fixed at the 8-digit tariff item and change by
notification. Everything here is an INDICATIVE, heading-level summary for teaching and
first-cut planning. Always confirm on the DGFT ITC-HS schedule, CBIC Customs Tariff /
ICEGATE and the current notifications before filing a Bill of Entry or Shipping Bill.
"""

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
IMPORT_DOCS = [
    "Bill of Entry (filed on ICEGATE)",
    "Commercial invoice",
    "Packing list",
    "Bill of Lading / Air Waybill",
    "Insurance certificate (if CIF not on invoice)",
    "Importer Exporter Code (IEC)",
    "Certificate of Origin (only if claiming FTA / preferential duty)",
    "Technical literature / catalogue (for classification queries)",
]
EXPORT_DOCS = [
    "Shipping Bill (filed on ICEGATE)",
    "Commercial invoice and packing list",
    "Importer Exporter Code (IEC) and AD code registration",
    "LUT / bond for zero-rated IGST export (or IGST refund route)",
    "Bill of Lading / Air Waybill",
    "Certificate of Origin (if buyer needs it)",
]

# ---------------------------------------------------------------------------
# Indicative rates (percent). Chapter defaults, then heading overrides.
# ---------------------------------------------------------------------------
CHAPTER_DEFAULT_BCD = {"84": 7.5, "85": 10.0, "88": 2.5, "90": 7.5, "36": 10.0}   # others: 7.5
CHAPTER_DEFAULT_IGST = {}                                                       # all: 18

BCD_OVERRIDES = {
    # IT / ITA-1 items usually at nil BCD
    "8471": 0.0, "8473": 0.0, "8523": 0.0, "8541": 0.0, "8542": 0.0,
    # Consumer electronics and appliances carry higher BCD
    "8415": 20.0, "8418": 15.0, "8450": 20.0, "8508": 20.0, "8509": 20.0, "8516": 20.0,
    "8517": 15.0, "8518": 20.0, "8528": 20.0, "8504": 15.0,
    # Aircraft / spacecraft
    "8802": 2.5, "8806": 10.0, "8807": 2.5,
    # Metal scrap carries low BCD
    "7204": 0.0, "7404": 2.5, "7503": 0.0, "7602": 2.5,
}
IGST_OVERRIDES = {
    # 5% slab after GST rate rationalisation (22 Sep 2025)
    "8432": 5.0, "8433": 5.0, "8436": 5.0, "8437": 5.0,   # agricultural machinery
    "8806": 5.0,                                          # drones
    "8802": 5.0, "8807": 5.0, "8805": 5.0,                # aircraft, parts, simulators
    "9018": 5.0, "9019": 5.0, "9020": 5.0, "9021": 5.0, "9022": 5.0,  # medical devices
    "9004": 5.0,                                          # spectacles
    "2710": 0.0,   # ATF, petrol, diesel are outside GST (lubricants are 18%: edit the rate)
}

SWS_RATE = 10.0  # Social Welfare Surcharge, % of BCD


# ---------------------------------------------------------------------------
# Policy rules
# ---------------------------------------------------------------------------
@dataclass
class PolicyInfo:
    import_policy: str = "Free"
    export_policy: str = "Free"
    licences: list = field(default_factory=list)
    notes: list = field(default_factory=list)


SCOMET_CAT5 = ("SCOMET licence from DGFT likely for export (Category 5: aerospace systems "
               "and specially designed components). Check the SCOMET list; End-User "
               "Certificate needed.")
SCOMET_CAT8 = ("Export may be SCOMET-controlled (Category 8: electronics, sensors, lasers, "
               "navigation, telecom) if it meets listed performance thresholds, e.g. "
               "space-qualified or radiation-hardened.")
BIS_CRS = "BIS registration (Compulsory Registration Scheme / Quality Control Order) for many items in this heading."
WPC = "WPC Equipment Type Approval (ETA) from DoT for wireless / radio equipment."
CDSCO = "CDSCO registration / import licence under Medical Devices Rules, 2017."
SPACE_EXEMPTION = ("If imported for the Indian space programme (ISRO / NSIL / IN-SPACe-authorised "
                   "entity), check the concessional customs entry for space goods in "
                   "Notification 50/2017-Customs; needs a Department of Space certificate.")

POLICY_RULES = {
    "8401": PolicyInfo("Free / Restricted at 8-digit level", "SCOMET (DAE)",
                       ["Department of Atomic Energy (DAE) clearance",
                        "SCOMET Category 0 / 4 export authorisation from DAE"],
                       ["Nuclear items are tightly controlled; check the 8-digit line."]),
    "8411": PolicyInfo(export_policy="Free, subject to SCOMET", licences=[SCOMET_CAT5]),
    "8412": PolicyInfo(export_policy="Free, subject to SCOMET",
                       licences=[SCOMET_CAT5],
                       notes=["Rocket engines and thrusters are MTCR / SCOMET-relevant.", SPACE_EXEMPTION]),
    "8456": PolicyInfo(export_policy="Free, subject to SCOMET",
                       licences=["Export of high-precision multi-axis machine tools may need SCOMET (Category 8: material processing)."]),
    "8457": PolicyInfo(export_policy="Free, subject to SCOMET",
                       licences=["Export of high-precision multi-axis machining centres may need SCOMET (Category 8: material processing)."]),
    "8458": PolicyInfo(export_policy="Free, subject to SCOMET",
                       licences=["Export of high-precision CNC lathes may need SCOMET (Category 8: material processing)."]),
    "8459": PolicyInfo(export_policy="Free, subject to SCOMET",
                       licences=["Export of high-precision CNC milling machines may need SCOMET (Category 8)."]),
    "8485": PolicyInfo(export_policy="Free, subject to SCOMET",
                       licences=["Some metal additive manufacturing machines are export-controlled; check SCOMET."]),
    "8486": PolicyInfo(export_policy="Free, subject to SCOMET",
                       licences=["Semiconductor manufacturing equipment: check SCOMET Category 8."]),
    "8471": PolicyInfo("Restricted for laptops, tablets, PCs and servers (8471 30/41/49); others Free",
                       licences=["Import Management System (IMS) authorisation from DGFT for restricted IT hardware",
                                 BIS_CRS],
                       notes=["Second-hand / refurbished computers are Restricted.",
                              "IMS was extended through calendar year 2026; confirm the current status."]),
    "8504": PolicyInfo(licences=[BIS_CRS]),
    "8506": PolicyInfo(licences=[BIS_CRS],
                       notes=["Lithium cells ship as dangerous goods (UN3090/3091): MSDS and DG declaration needed."]),
    "8507": PolicyInfo(licences=[BIS_CRS, "EPR registration under Battery Waste Management Rules, 2022"],
                       notes=["Lithium-ion batteries ship as Class 9 dangerous goods (UN3480/3481): "
                              "MSDS, UN38.3 test summary and DG declaration needed.", SPACE_EXEMPTION]),
    "8517": PolicyInfo("Free (satellite phones need DoT permission)",
                       licences=[WPC, "TEC / MTCTE certification for telecom equipment", BIS_CRS],
                       notes=[SCOMET_CAT8]),
    "8525": PolicyInfo(licences=[WPC, "BIS registration for CCTV cameras"],
                       notes=[SCOMET_CAT8, SPACE_EXEMPTION]),
    "8526": PolicyInfo(export_policy="Free, subject to SCOMET", licences=[WPC],
                       notes=[SCOMET_CAT8 + " Radar and GNSS receivers for launch vehicles are typical cases."]),
    "8528": PolicyInfo(licences=[BIS_CRS]),
    "8529": PolicyInfo(licences=[WPC + " (for complete radio modules)"], notes=[SCOMET_CAT8, SPACE_EXEMPTION]),
    "8540": PolicyInfo(export_policy="Free, subject to SCOMET", notes=[SCOMET_CAT8 + " Includes some microwave tubes (TWTs)."]),
    "8541": PolicyInfo(licences=["BIS registration for solar PV modules; ALMM listing needed for government-funded solar projects"],
                       notes=[SCOMET_CAT8, "Solar cells and modules attract higher BCD than other semiconductors; check the 8-digit rate.",
                              SPACE_EXEMPTION]),
    "8542": PolicyInfo(notes=[SCOMET_CAT8, SPACE_EXEMPTION]),
    "8543": PolicyInfo(notes=[SCOMET_CAT8 + " Covers some TWT amplifiers, signal generators, LNAs."]),
    "8549": PolicyInfo("Restricted", "Restricted",
                       ["Permission from MoEFCC under Hazardous and Other Wastes Rules, 2016"],
                       ["Import of e-waste for disposal is not allowed."]),
    "8802": PolicyInfo("Free, subject to DGCA / sector conditions", "Free, subject to SCOMET",
                       ["DGCA approval / NOC for aircraft import", SCOMET_CAT5],
                       ["Satellites and launch vehicles are usually handled through the Department of Space.",
                        SPACE_EXEMPTION]),
    "8806": PolicyInfo("Prohibited (with exemptions)", "Free, subject to SCOMET",
                       ["Import of drones in CBU / SKD / CKD form is prohibited by DGFT Notification 54/2015-20 "
                        "(9 Feb 2022); exempt for R&D by government entities and recognised institutions, "
                        "defence and security, with authorisation",
                        "Registration on DGCA Digital Sky under Drone Rules, 2021", SCOMET_CAT5],
                       ["Drone components are Free to import."]),
    "8807": PolicyInfo(export_policy="Free, subject to SCOMET",
                       licences=[SCOMET_CAT5, "Airworthiness release certificate (e.g. FAA 8130-3 / EASA Form 1) for aircraft parts"],
                       notes=[SPACE_EXEMPTION]),
    "8804": PolicyInfo(notes=[SPACE_EXEMPTION]),
    "9013": PolicyInfo(export_policy="Free, subject to SCOMET", notes=[SCOMET_CAT8 + " Applies to some high-power lasers."]),
    "9014": PolicyInfo(export_policy="Free, subject to SCOMET",
                       licences=["SCOMET licence likely for export of gyroscopes, IMUs, star / sun sensors "
                                 "(Category 5 / 8: navigation and avionics)"],
                       notes=[SPACE_EXEMPTION]),
    "9018": PolicyInfo(licences=[CDSCO], notes=["Import of second-hand medical devices is Restricted."]),
    "9019": PolicyInfo(licences=[CDSCO]),
    "9021": PolicyInfo(licences=[CDSCO]),
    "9022": PolicyInfo(licences=["AERB licence / type approval for X-ray and radiation equipment", CDSCO + " (medical use)"]),
    "9027": PolicyInfo(notes=[SCOMET_CAT8 + " Some mass spectrometers and detectors are listed."]),
    "9028": PolicyInfo(licences=["BIS certification for electricity / water meters"]),
    "9030": PolicyInfo(notes=[SCOMET_CAT8 + " High-frequency analysers and radiation detectors may be listed."]),
    "9031": PolicyInfo(notes=["Some CMMs and test systems are dual-use; check SCOMET Category 8 before export."]),
}

STEEL_QCO = "BIS certification under the Steel and Steel Products Quality Control Orders (most flat, long and stainless products)."
ALU_QCO = "BIS certification under the Aluminium and Aluminium Alloys Quality Control Order for many products."
SCRAP = ["Pre-Shipment Inspection Certificate (PSIC) from an approved agency",
         "Compliance with Hazardous and Other Wastes Rules, 2016 (no radioactive / explosive contamination)"]
SCOMET_MATERIALS = ("Export may be SCOMET-controlled (Category 3 / 5 / 8: materials) for high-strength grades "
                    "listed for missile or nuclear use, e.g. maraging steel, high-strength aluminium alloys, "
                    "titanium alloys, carbon / aramid fibre, tungsten and niobium alloys.")
PROPELLANT = ("Rocket propellant or its ingredient: export likely needs a SCOMET licence (Category 5); "
              "storage needs PESO / MSIHC compliance.")
DG = "Ships as dangerous goods: MSDS, UN number and DG declaration required."

for code in ["7208", "7209", "7210", "7211", "7212", "7213", "7214", "7216", "7217", "7219",
             "7220", "7222", "7223", "7225", "7226", "7228"]:
    POLICY_RULES[code] = PolicyInfo(licences=[STEEL_QCO])
for code in ["7224", "7225", "7228"]:
    POLICY_RULES[code] = PolicyInfo(export_policy="Free, subject to SCOMET",
                                    licences=[STEEL_QCO, SCOMET_MATERIALS],
                                    notes=["Maraging steel (rocket motor cases) is a listed material.", SPACE_EXEMPTION])
for code in ["7601", "7604", "7605", "7606", "7607", "7608"]:
    POLICY_RULES[code] = PolicyInfo(export_policy="Free, subject to SCOMET for listed alloys",
                                    licences=[ALU_QCO], notes=[SCOMET_MATERIALS, SPACE_EXEMPTION])
for code in ["7204", "7404", "7503", "7602"]:
    POLICY_RULES[code] = PolicyInfo("Free, subject to conditions", licences=SCRAP)
for code in ["7505", "7506", "7507", "8101", "8102", "8103", "8108", "8112", "5402", "6815", "7019"]:
    POLICY_RULES[code] = PolicyInfo(export_policy="Free, subject to SCOMET for listed grades",
                                    notes=[SCOMET_MATERIALS, SPACE_EXEMPTION])
POLICY_RULES["8112"].notes.insert(0, "Beryllium is toxic and its export is tightly controlled.")
for code in ["2825", "2928", "2811", "2829"]:
    POLICY_RULES[code] = PolicyInfo(export_policy="Free, subject to SCOMET",
                                    licences=[PROPELLANT],
                                    notes=[DG, "Covered by the Manufacture, Storage and Import of Hazardous "
                                               "Chemical (MSIHC) Rules, 1989.", SPACE_EXEMPTION])
POLICY_RULES["2804"] = PolicyInfo(notes=[DG + " Cryogenic liquids (LOX, LH2, LN2) need approved cryogenic containers; "
                                              "PESO rules apply to compressed gas cylinders.", SPACE_EXEMPTION])
POLICY_RULES["2710"] = PolicyInfo("Free for most items; some (e.g. SKO kerosene) canalised through STE",
                                  "Free / STE at 8-digit level",
                                  ["Canalised items are imported only through the designated State Trading Enterprise (e.g. IOCL)",
                                   "PESO licence for storage of petroleum (Petroleum Rules, 2002)"],
                                  ["ATF, petrol and diesel are outside GST; customs levies other duties instead, so the IGST "
                                   "default here is 0%. Lubricating oils attract 18% IGST.", DG])
for code in ["3601", "3602", "3603"]:
    POLICY_RULES[code] = PolicyInfo("Restricted", "Free, subject to SCOMET",
                                    ["Import licence under the Explosives Rules, 2008 from PESO",
                                     "SCOMET licence for export of propellants and pyro devices (Category 5; Category 6 if military)"],
                                    ["Ships as Class 1 dangerous goods (explosives); special packaging and transport approval.",
                                     SPACE_EXEMPTION])


def get_policy(hsn4: str) -> dict:
    info = POLICY_RULES.get(hsn4, PolicyInfo())
    return {
        "import_policy": info.import_policy,
        "export_policy": info.export_policy,
        "licences": info.licences or ["No specific licence at heading level; check the 8-digit line."],
        "notes": info.notes,
        "import_documents": IMPORT_DOCS,
        "export_documents": EXPORT_DOCS,
    }


def default_rates(hsn4: str) -> dict:
    ch = hsn4[:2]
    return {
        "bcd": BCD_OVERRIDES.get(hsn4, CHAPTER_DEFAULT_BCD.get(ch, 7.5)),
        "igst": IGST_OVERRIDES.get(hsn4, CHAPTER_DEFAULT_IGST.get(ch, 18.0)),
        "sws": SWS_RATE,
    }


def estimate_duty(assessable_value: float, bcd_pct: float, igst_pct: float,
                  sws_pct: float = SWS_RATE) -> dict:
    """
    Indian import duty estimate.
        BCD   = AV x BCD%
        SWS   = BCD x 10%
        IGST  = (AV + BCD + SWS) x IGST%
        Total = BCD + SWS + IGST
    IGST is normally available as input tax credit to a GST-registered importer.
    """
    bcd = assessable_value * bcd_pct / 100
    sws = bcd * sws_pct / 100
    igst = (assessable_value + bcd + sws) * igst_pct / 100
    total = bcd + sws + igst
    return {
        "assessable_value": round(assessable_value, 2),
        "bcd": round(bcd, 2),
        "sws": round(sws, 2),
        "igst": round(igst, 2),
        "total_duty": round(total, 2),
        "landed_cost": round(assessable_value + total, 2),
        "effective_rate_pct": round(100 * total / assessable_value, 2) if assessable_value else 0.0,
    }


if __name__ == "__main__":
    r = default_rates("8807")
    print(r, estimate_duty(1_000_000, r["bcd"], r["igst"]))
    print(get_policy("8806")["import_policy"])
