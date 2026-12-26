"""Smart Retail - Streamlit app. Run with:  streamlit run app.py"""

import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smart Retail")

# The Gemini key is optional. On Streamlit Cloud it is kept in Secrets, never in the code.
try:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass

import agents   # loads the dataset and finds the Apriori rules (once)

st.title("Smart Retail")
st.caption("Five AI agents check a self-scan shopping basket and tell the cashier: pass, spot check or re-scan.")


# ---------- 1. The basket ----------

st.header("1. The basket")

SAMPLES = {
    "Long visit, few items, 3 removed": ("2 x Whole Mlk    Rs 440\nYoghurt          Rs 180\nsausage          Rs 650", 1000, 28, 3),
    "Normal weekly shop": ("whole milk      Rs 220\nrolls/buns      Rs 120\nsoda            Rs 150", 1000, 11, 0),
    "Slow visit, few items": ("chocolate   Rs 350\nbutter      Rs 450", 0, 30, 0),
    "Messy spelling": ("tropicl fruit   Rs 300\nbotled water    Rs 90\nroot vegtables  Rs 160\ncitrus friut    Rs 240", 2000, 14, 0),
}
name = st.selectbox("Try a sample basket", list(SAMPLES))
sample_receipt, sample_member, sample_minutes, sample_removed = SAMPLES[name]

# the key changes with the sample, so picking a sample refills the boxes
receipt = st.text_area("Receipt (one item per line)", sample_receipt, height=130, key="receipt " + name)
member = st.number_input("Member number (0 = new customer)", 0, 9999, sample_member, key="member " + name)
minutes = st.slider("Minutes in store", 1, 60, sample_minutes, key="minutes " + name)
removed = st.slider("Items scanned, then removed", 0, 5, sample_removed, key="removed " + name)


# ---------- 2. The agents ----------

st.header("2. The agents")

inputs = (receipt, member, minutes, removed)
feedback = st.session_state.setdefault("feedback", {"right": 0, "wrong": 0})


def vote(answer):
    feedback[answer] += 1
    st.session_state["voted"] = True


if st.button("Run the agents", type="primary"):
    basket = {"receipt": receipt, "member": member, "minutes": minutes, "removed": removed}
    ran = []
    for step in agents.build_graph().stream(basket, stream_mode="updates"):
        for agent, output in step.items():      # each step is one agent and what it added
            ran.append(agent)
            basket.update(output)
    # keep the result, so it stays on screen when a feedback button is pressed
    st.session_state["result"] = (inputs, basket, ran)
    st.session_state["voted"] = False

result = st.session_state.get("result")
if result and result[0] == inputs:      # show the result only for the basket on screen
    basket, ran = result[1], result[2]
    st.caption("Agents that ran: " + " → ".join(ran))

    st.subheader("Agent 1: Receipt Reader")
    st.write("Reads quantity, name and price from each line with regex.")
    st.dataframe(pd.DataFrame(basket["lines"]), hide_index=True)

    st.subheader("Agent 2: Product Matcher")
    st.write("Fixes spelling by finding the closest product name (Levenshtein distance).")
    st.dataframe(pd.DataFrame(basket["matches"]), hide_index=True)

    st.subheader("Agent 3: Basket Miner")
    st.write("Uses Apriori rules to see what is often bought with these items.")
    if basket["suggestions"]:
        st.dataframe(pd.DataFrame(basket["suggestions"]), hide_index=True)
    else:
        st.write("No rule matches this basket.")

    st.subheader("Agent 4: Risk Scorer")
    st.write("Gives points for each unusual sign. 30 or more = spot check, 60 or more = re-scan.")
    if basket["reasons"]:
        signs = {"Points": [f"+{points}" for points in basket["points"]], "Reason": basket["reasons"]}
        st.dataframe(pd.DataFrame(signs), hide_index=True)
    else:
        st.write("No unusual sign found, so 0 points.")
    st.metric("Risk score (total)", basket["risk"])
    if basket["decision"] == "Pass":
        st.success("✓ Pass: this basket looks normal. Let the customer go.")
    elif basket["decision"] == "Spot check":
        st.warning("◐ Spot check: check one or two items against the receipt.")
    else:
        st.error("✕ Re-scan: scan the whole basket again.")

    st.subheader("Agent 5: Cashier Advisor")
    if "advice" in basket:
        st.write("Writes a polite message for the cashier.")
        st.info(basket["advice"])
        st.caption("Written by: " + basket["written_by"])

        st.subheader("Cashier feedback")
        st.write("After checking the basket, the cashier says if the check was needed.")
        if not st.session_state["voted"]:
            yes, no, space = st.columns([1, 1, 2])
            yes.button("Check was right", on_click=vote, args=("right",))
            no.button("Check was wrong", on_click=vote, args=("wrong",))
        st.write(f"This session: {feedback['right']} right, {feedback['wrong']} wrong.")
        st.caption("Demo only. Clicks are not saved and the score does not learn from them.")
    else:
        st.write("Skipped. The basket passed, so the graph ended before this agent.")
else:
    st.write("Pick a sample or type a receipt, then press the button.")


# ---------- 3. The dataset ----------

st.header("3. The dataset")
st.write("Groceries dataset from Kaggle. The agents learn from it before they check a basket.")

a, b, c = st.columns(3)
a.metric("Purchases", f"{len(agents.df):,}")
b.metric("Customers", f"{agents.df['Member_number'].nunique():,}")
c.metric("Products", len(agents.CATALOG))

st.subheader("Top 10 products")
top = agents.df["itemDescription"].value_counts().head(10).reset_index()
top.columns = ["product", "times bought"]
st.bar_chart(top, x="product", y="times bought", horizontal=True, sort="-times bought")

st.subheader("How many items are in a basket")
sizes = agents.baskets["size"].value_counts().sort_index().reset_index()
sizes.columns = ["items in basket", "baskets"]
st.bar_chart(sizes, x="items in basket", y="baskets")

st.subheader("Strongest Apriori rules")
rules = agents.RULES.head(10)[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
rules["antecedents"] = rules["antecedents"].apply(lambda items: ", ".join(sorted(items)))
rules["consequents"] = rules["consequents"].apply(lambda items: ", ".join(sorted(items)))
st.dataframe(rules.round(2), hide_index=True)

st.caption("Limits: an unusual basket is not proof of theft, and the points were chosen by us, not learned from real theft data.")
