"""Smart Retail - Streamlit app. Run with:  streamlit run app.py"""

import base64
import html
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import agents

HERE = Path(__file__).parent
st.set_page_config(page_title="Smart Retail", page_icon=str(HERE / "assets" / "icon.png"), layout="wide")

# The Gemini key is optional. On Streamlit Cloud it is kept in Secrets, never in the code.
try:
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass
GEMINI_ON = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))

# ---------- colours ----------
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
STATUS = {"Pass": "#0aac23", "Spot check": "#fbb315", "Re-scan": "#dc3c3d"}
STATUS_ICON = {"Pass": "✓", "Spot check": "◐", "Re-scan": "✕"}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&display=swap');
.block-container { padding-top: 2.2rem; max-width: 1180px; }
.brand { display: flex; align-items: center; gap: 16px; margin-bottom: 6px; }
.brand img { width: 56px; height: 56px; }
.brand h1 { font-family: 'Space Grotesk', sans-serif; font-size: 34px; font-weight: 700;
            margin: 0; padding: 0; letter-spacing: -0.02em; color: #182033; }
.brand p { margin: 2px 0 0; color: #5b6477; font-size: 15px; }
.verdict { border-radius: 14px; padding: 18px 20px; background: #ffffff; border: 1px solid #dfe5ef;
           border-left-width: 8px; margin: 6px 0 14px; }
.verdict .label { font-family: 'Space Grotesk', sans-serif; font-size: 26px; font-weight: 700; color: #182033; }
.verdict .score { color: #5b6477; font-size: 14px; margin-top: 2px; }
.verdict .advice { margin-top: 10px; font-size: 16px; color: #182033; }
.verdict .by { margin-top: 8px; font-size: 12px; color: #7a8296; }
.chain { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 4px 0 12px; }
.chip { border-radius: 999px; padding: 6px 12px; font-size: 13px; border: 1px solid #cfd8e6; background: #ffffff; color: #182033; }
.chip.ran { background: #257de0; border-color: #257de0; color: #ffffff; }
.chip.skipped { color: #8a93a6; border-style: dashed; }
.arrow { color: #8a93a6; }
</style>
""", unsafe_allow_html=True)

icon_b64 = base64.b64encode((HERE / "assets" / "icon.svg").read_bytes()).decode()
st.markdown(f"""
<div class="brand">
  <img src="data:image/svg+xml;base64,{icon_b64}" alt="">
  <div>
    <h1>Smart Retail</h1>
    <p>Five AI agents check a self-scan shopping basket and tell the cashier: pass, spot check or re-scan.</p>
  </div>
</div>
""", unsafe_allow_html=True)


# ---------- data (built once, then cached) ----------

@st.cache_resource(show_spinner="Reading the grocery dataset and mining rules...")
def get_knowledge():
    return agents.knowledge()


@st.cache_resource
def get_graph():
    return agents.build_graph()


@st.cache_data(show_spinner="Scoring every basket...")
def get_scored():
    k = get_knowledge()
    scored = agents.score_all_baskets(k["baskets"], k["rules"])
    scored["items"] = scored["itemDescription"].apply(", ".join)
    return scored.drop(columns=["itemDescription"])


K = get_knowledge()
df, baskets, rules = K["df"], K["baskets"], K["rules"]


# ---------- chart helpers ----------

def finish(chart, height):
    return (chart.properties(height=height, background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID,
                            tickColor=GRID, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_title(color=INK, fontSize=15, anchor="start", subtitleColor=MUTED, subtitleFontSize=12))


def ranked_bars(data, label, value, value_title, title, subtitle="", fmt=","):
    base = alt.Chart(data, title=alt.Title(title, subtitle=subtitle)).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X(f"{value}:Q", title=value_title))
    bars = base.mark_bar(size=18, cornerRadiusEnd=4, color=BLUE).encode(
        tooltip=[alt.Tooltip(f"{label}:N", title="Item"), alt.Tooltip(f"{value}:Q", title=value_title, format=fmt)])
    text = base.mark_text(align="left", dx=6, color=INK).encode(text=alt.Text(f"{value}:Q", format=fmt))
    return finish(bars + text, 34 * len(data) + 60)


tab_check, tab_data, tab_rules, tab_risk, tab_about = st.tabs(
    ["Check a basket", "Dataset", "Shopping patterns", "Risk overview", "About"])


# =====================================================================
# Tab 1: run the agents on one basket
# =====================================================================

SAMPLES = {
    "Normal weekly shop": {
        "receipt": "whole milk      Rs 220\nrolls/buns      Rs 120\nsoda            Rs 150",
        "member": 1000, "minutes": 11, "removed": 0},
    "Long visit, few items, 3 removed": {
        "receipt": "2 x Whole Mlk    Rs 440\nYoghurt          Rs 180\nsausage          Rs 650",
        "member": 1000, "minutes": 28, "removed": 3},
    "New customer, slow visit": {
        "receipt": "chocolate   Rs 350\nbutter      Rs 450",
        "member": 0, "minutes": 30, "removed": 0},
    "Messy spelling": {
        "receipt": "tropicl fruit   Rs 300\nbotled water    Rs 90\nroot vegtables  Rs 160\ncitrus friut    Rs 240",
        "member": 2000, "minutes": 14, "removed": 0},
}
AGENT_NAMES = {"receipt_reader": "Receipt Reader", "product_matcher": "Product Matcher",
               "basket_miner": "Basket Miner", "risk_scorer": "Risk Scorer",
               "cashier_advisor": "Cashier Advisor"}


def load_sample():
    sample = SAMPLES[st.session_state["sample"]]
    st.session_state["receipt"] = sample["receipt"]
    st.session_state["member"] = sample["member"]
    st.session_state["minutes"] = sample["minutes"]
    st.session_state["removed"] = sample["removed"]


if "receipt" not in st.session_state:
    st.session_state["sample"] = "Long visit, few items, 3 removed"
    load_sample()

with tab_check:
    left, right = st.columns([5, 7], gap="large")

    with left:
        st.subheader("The basket")
        st.selectbox("Try a sample basket", list(SAMPLES), key="sample", on_change=load_sample)
        st.text_area("Receipt (one item per line, edit it freely)", key="receipt", height=150, max_chars=600,
                     help="Format: quantity x item name Rs price. Quantity and price are optional. "
                          "Prices in the samples are made up.")
        st.number_input("Member number (0 = new customer)", min_value=0, max_value=9999, step=1, key="member",
                        help="Members 1000 to 4999 exist in the dataset.")
        st.slider("Minutes in store (simulated)", 1, 60, key="minutes")
        st.slider("Items scanned, then removed (simulated)", 0, 6, key="removed")
        language = st.radio("Advice language", ["English", "Roman Urdu"], horizontal=True,
                            help="Used only when Gemini writes the advice.")
        run = st.button("Run the agents", type="primary", width="stretch")
        st.caption("Cashier Advisor: " + ("Gemini is connected." if GEMINI_ON
                                          else "no Gemini key set, so advice comes from a fixed template."))

    with right:
        st.subheader("The agents")
        if not run:
            st.info("Pick a sample or type a receipt, then press **Run the agents**.")
        elif not st.session_state["receipt"].strip():
            st.warning("The receipt is empty. Type at least one item.")
        else:
            start = {"receipt_text": st.session_state["receipt"], "member": int(st.session_state["member"]),
                     "minutes": int(st.session_state["minutes"]), "removed": int(st.session_state["removed"]),
                     "language": language}
            result, ran = dict(start), []
            verdict_slot = st.container()      # filled at the end, but shown on top

            with st.status("Agents are working...", expanded=True) as status:
                for step in get_graph().stream(start, stream_mode="updates"):
                    for agent, output in step.items():
                        ran.append(agent)
                        result.update(output)
                        st.markdown(f"**{len(ran)}. {AGENT_NAMES[agent]}**")

                        if agent == "receipt_reader":
                            st.caption("Data extraction with regex: quantity, name and price from each line.")
                            st.dataframe(pd.DataFrame(output["lines"]), hide_index=True, width="stretch")
                        elif agent == "product_matcher":
                            st.caption("Fuzzy matching with Levenshtein distance against the 167 catalog items.")
                            if output["matches"]:
                                st.dataframe(pd.DataFrame(output["matches"]), hide_index=True, width="stretch")
                            if output["unknown"]:
                                st.write("Not recognised: " + ", ".join(output["unknown"]))
                        elif agent == "basket_miner":
                            st.caption("Apriori rules: what customers with these items often also buy.")
                            if output["suggestions"]:
                                st.dataframe(pd.DataFrame(output["suggestions"]), hide_index=True, width="stretch")
                            else:
                                st.write("No rule applies to this basket.")
                        elif agent == "risk_scorer":
                            st.caption("Anomaly detection with points: how unusual is this basket?")
                            st.write(f"Risk score **{output['risk']}**, decision **{output['decision']}**")
                            for reason in output["reasons"]:
                                st.write("- " + reason)
                        elif agent == "cashier_advisor":
                            st.caption("Writes the message for the cashier.")
                            st.write(output["advice"])
                status.update(label=f"Done. {len(ran)} of 5 agents ran. Their work, step by step:",
                              state="complete", expanded=True)

            chips = []
            for agent in agents.AGENTS:
                state = "ran" if agent in ran else "skipped"
                note = "" if agent in ran else " (skipped)"
                chips.append(f'<span class="chip {state}">{AGENT_NAMES[agent]}{note}</span>')
            verdict_slot.markdown('<div class="chain">' + '<span class="arrow">→</span>'.join(chips) + "</div>",
                                  unsafe_allow_html=True)

            decision = result["decision"]
            verdict_slot.markdown(f"""
<div class="verdict" style="border-left-color: {STATUS[decision]};">
  <div class="label">{STATUS_ICON[decision]} {decision}</div>
  <div class="score">Risk score {result['risk']} · {len(result['items'])} known item(s) · receipt total Rs {result['total']:,.0f}</div>
  <div class="advice">{html.escape(result['advice'])}</div>
  <div class="by">Written by: {html.escape(result['advice_by'])}</div>
</div>
""", unsafe_allow_html=True)
            if "cashier_advisor" not in ran:
                verdict_slot.caption("The graph skipped the Cashier Advisor because the basket passed. "
                                     "Only risky baskets are sent to the LLM.")


# =====================================================================
# Tab 2: the dataset
# =====================================================================

with tab_data:
    st.subheader("The grocery dataset")
    raw_rows = 38765
    a, b, c, d = st.columns(4)
    a.metric("Rows after cleaning", f"{len(df):,}", help=f"{raw_rows:,} rows in the file, {raw_rows - len(df)} duplicates removed")
    b.metric("Customers", f"{df['Member_number'].nunique():,}")
    c.metric("Different items", f"{df['itemDescription'].nunique():,}")
    d.metric("Baskets", f"{len(baskets):,}", help=f"One customer on one day. {baskets['size'].mean():.2f} items on average")

    top = df["itemDescription"].value_counts().head(10).rename_axis("item").reset_index(name="count")
    st.altair_chart(ranked_bars(top, "item", "count", "Times bought", "Top 10 items"), width="stretch", theme=None)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        sizes = baskets["size"].value_counts().sort_index().rename_axis("size").reset_index(name="baskets")
        chart = alt.Chart(sizes, title=alt.Title("Basket size", subtitle="Most baskets have only 2 items")).mark_bar(
            size=22, cornerRadiusEnd=4, color=BLUE).encode(
            x=alt.X("size:O", title="Items in the basket", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("baskets:Q", title="Baskets"),
            tooltip=[alt.Tooltip("size:O", title="Items"), alt.Tooltip("baskets:Q", title="Baskets", format=",")])
        st.altair_chart(finish(chart, 300), width="stretch", theme=None)
    with col2:
        monthly = df.set_index("Date").resample("MS").size().rename("items").reset_index()
        chart = alt.Chart(monthly, title=alt.Title("Items sold per month", subtitle="January 2014 to December 2015")).mark_line(
            strokeWidth=2, color=BLUE, point=alt.OverlayMarkDef(size=60, filled=True, color=BLUE)).encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0, tickCount=6)),
            y=alt.Y("items:Q", title="Items sold", scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip("Date:T", title="Month", format="%B %Y"), alt.Tooltip("items:Q", title="Items", format=",")])
        st.altair_chart(finish(chart, 300), width="stretch", theme=None)

    st.caption("Cleaning: the Date column came in two formats (21-07-2015 and 5/1/2015). Both are read as "
               "day-month-year, and 759 duplicate rows were removed. Source: Groceries dataset by Heeral Dedhia on Kaggle.")
    with st.expander("Show the first 100 cleaned rows"):
        st.dataframe(df.head(100), hide_index=True, width="stretch")


# =====================================================================
# Tab 3: Apriori rules
# =====================================================================

with tab_rules:
    st.subheader("What is bought together")
    st.write(f"Apriori on one basket per customer (support at least 5%). "
             f"**{len(rules)} rules** have lift of at least 1.2 and confidence of at least 0.3.")

    table = rules.copy()
    table["rule"] = table.apply(lambda r: ", ".join(sorted(r["antecedents"])) + "  →  " + ", ".join(sorted(r["consequents"])), axis=1)
    top_rules = table[["rule", "lift"]].head(10)
    bars = ranked_bars(top_rules, "rule", "lift", "Lift", "Top 10 rules by lift",
                       "Lift 1.0 means no link. These links are real but weak.", fmt=".2f")
    st.altair_chart(bars, width="stretch", theme=None)

    st.dataframe(table[["rule", "support", "confidence", "lift"]], hide_index=True, width="stretch",
                 column_config={"support": st.column_config.NumberColumn(format="%.3f"),
                                "confidence": st.column_config.NumberColumn(format="%.2f"),
                                "lift": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Baskets of one day are too small (2 to 3 items) for Apriori: at 1% support no rule had lift above 1. "
               "So each customer's whole history is used as one basket.")


# =====================================================================
# Tab 4: risk scores for every basket
# =====================================================================

with tab_risk:
    st.subheader("Risk score on all 14,963 baskets")
    st.warning("Simulated: time in store, removed items and the 300 suspicious baskets are made up, "
               "because the dataset does not have them. These numbers show that the method runs, not real-world accuracy.",
               icon="⚠️")
    scored = get_scored()
    counts = scored["decision"].value_counts()
    planted = scored[scored["planted"]]
    caught = int((planted["decision"] != "Pass").sum())
    false_alarms = int(((~scored["planted"]) & (scored["decision"] != "Pass")).sum())

    a, b, c, d = st.columns(4)
    a.metric("Baskets to check", f"{len(scored) - counts['Pass']:,}", help=f"Out of {len(scored):,} baskets")
    b.metric("Passed", f"{counts['Pass'] / len(scored):.1%}")
    c.metric("Planted baskets caught", f"{caught} / {len(planted)}")
    d.metric("False alarms", f"{false_alarms}", help="Normal baskets that were flagged for a check")

    col1, col2 = st.columns(2, gap="large")
    with col1:
        flagged = pd.DataFrame({"decision": ["Spot check", "Re-scan"],
                                "baskets": [int(counts["Spot check"]), int(counts["Re-scan"])]})
        base = alt.Chart(flagged, title=alt.Title("Flagged baskets (simulated)",
                                                  subtitle=f"The other {counts['Pass']:,} baskets passed")).encode(
            y=alt.Y("decision:N", sort=["Spot check", "Re-scan"], title=None),
            x=alt.X("baskets:Q", title="Baskets"))
        bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
            color=alt.Color("decision:N", legend=None,
                            scale=alt.Scale(domain=list(STATUS), range=list(STATUS.values()))),
            tooltip=[alt.Tooltip("decision:N", title="Decision"), alt.Tooltip("baskets:Q", title="Baskets", format=",")])
        text = base.mark_text(align="left", dx=6, color=INK).encode(text=alt.Text("baskets:Q", format=","))
        st.altair_chart(finish(bars + text, 170), width="stretch", theme=None)

        st.write("**Planted or normal, by decision**")
        cross = pd.crosstab(scored["planted"].map({True: "Planted (300)", False: "Normal"}), scored["decision"])
        st.dataframe(cross[["Pass", "Spot check", "Re-scan"]].rename_axis("Basket"), width="stretch")
    with col2:
        st.write("**How the score is built**")
        st.dataframe(pd.DataFrame([
            ["20+ minutes in store, 3 or fewer items", 30, "simulated"],
            ["2 or more items removed after scanning", 25, "simulated"],
            ["Less than half the customer's usual size", 20, "real data"],
            ["A partner item from a rule is missing", 10, "real data"],
            ["Customer has only one visit", 10, "real data"],
        ], columns=["Sign", "Points", "Comes from"]), hide_index=True, width="stretch")
        st.write("0 to 30 points: **Pass**. 31 to 60: **Spot check**. Above 60: **Re-scan**.")

    with st.expander("Show the 50 riskiest baskets"):
        show = scored.sort_values("risk", ascending=False).head(50)
        st.dataframe(show[["Member_number", "Date", "items", "size", "minutes", "removed", "risk", "decision", "planted"]],
                     hide_index=True, width="stretch",
                     column_config={"Date": st.column_config.DateColumn(format="DD MMM YYYY")})


# =====================================================================
# Tab 5: about
# =====================================================================

with tab_about:
    st.subheader("About this project")
    st.write("Smart Retail is a Data Mining course project. It is the AI part of a Scan & Go shopping idea: "
             "customers scan items on their phone, and instead of re-scanning every trolley, the cashier "
             "is told which baskets need a check.")
    st.dataframe(pd.DataFrame([
        ["1. Receipt Reader", "Reads quantity, item and price from receipt text", "Data extraction, regex"],
        ["2. Product Matcher", "Fixes spelling and maps names to the catalog", "Levenshtein distance"],
        ["3. Basket Miner", "Finds what is usually bought with these items", "Apriori association rules"],
        ["4. Risk Scorer", "Scores how unusual the basket is", "Anomaly detection with points"],
        ["5. Cashier Advisor", "Writes the advice for the cashier (only for risky baskets)", "LLM (Gemini)"],
    ], columns=["Agent", "Job", "Technique"]), hide_index=True, width="stretch")
    st.write("The agents are nodes of a **LangGraph** graph. After the Risk Scorer the graph chooses a path: "
             "a basket that passes ends there, a risky basket goes on to the Cashier Advisor.")
    st.write("**Limits.** An unusual basket is not proof of theft, so the app only says \"check\". "
             "The point values are our own choice, not learned from a real store. "
             "Time in store, removed items and the planted baskets are simulated. "
             "The Apriori rules are weak (best lift 1.33).")
    st.write("Code: [github.com/jawadhasuna/Smart-Retail](https://github.com/jawadhasuna/Smart-Retail)")
