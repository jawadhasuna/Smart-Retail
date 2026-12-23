"""
Smart Retail - the agent network.

Part A learns from the grocery dataset (the same steps as analysis.ipynb).
Part B is the network of five agents, built with LangGraph.

    Receipt Reader -> Product Matcher -> Basket Miner -> Risk Scorer
                                                             |
                                       Pass  <---------------+---------------> Cashier Advisor (LLM)
"""

import os
import re
from functools import lru_cache
from typing import TypedDict

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from langgraph.graph import StateGraph, START, END

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "groceries.csv")
MODEL = "gemini-3.5-flash-lite"


# =====================================================================
# Part A: learn from the dataset (notebook steps 1 to 4)
# =====================================================================

def load_data(path=DATA_FILE):
    """Steps 1 and 2: load the file, fix the two date formats, drop duplicates."""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"].str.replace("/", "-"), format="%d-%m-%Y")
    df = df.drop_duplicates()
    return df


def make_baskets(df):
    """Step 2.4 and 4.3: one basket per customer per day, plus each customer's habits."""
    baskets = df.groupby(["Member_number", "Date"])["itemDescription"].apply(list).reset_index()
    baskets["size"] = baskets["itemDescription"].apply(len)
    baskets["avg_size"] = baskets.groupby("Member_number")["size"].transform("mean")
    baskets["visits"] = baskets.groupby("Member_number")["size"].transform("count")
    return baskets


def mine_rules(df, min_support=0.05, min_lift=1.2, min_confidence=0.3):
    """Step 3: Apriori on one basket per customer, then keep the stronger rules."""
    customer_baskets = df.groupby("Member_number")["itemDescription"].apply(lambda x: sorted(set(x)))
    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit_transform(customer_baskets), columns=te.columns_)
    frequent = apriori(onehot, min_support=min_support, use_colnames=True)
    rules = association_rules(frequent, metric="lift", min_threshold=min_lift)
    rules = rules[rules["confidence"] >= min_confidence].sort_values("lift", ascending=False)
    return rules[["antecedents", "consequents", "support", "confidence", "lift"]].reset_index(drop=True)


def has_missing_partner(items, rule_list):
    """True when a basket has the first half of a rule but not the second half."""
    items = set(items)
    for a, c in rule_list:
        if a <= items and not c <= items:
            return True
    return False


def decide(score):
    """Turn a risk score into a decision for the cashier."""
    if score > 60:
        return "Re-scan"
    if score > 30:
        return "Spot check"
    return "Pass"


def score_all_baskets(baskets, rules):
    """Step 4: add simulated scan data, plant 300 suspicious baskets, score every basket.

    The dataset has no "time in store" or "removed items", so those two columns
    are simulated. The 300 planted baskets are simulated too.
    """
    baskets = baskets.copy()
    rng = np.random.default_rng(42)
    n = len(baskets)

    baskets["minutes"] = 5 + 2 * baskets["size"] + rng.integers(0, 8, n)
    baskets["removed"] = rng.choice([0, 1, 2], n, p=[0.85, 0.12, 0.03])

    baskets["planted"] = False
    idx = baskets.sample(300, random_state=42).index
    baskets.loc[idx, "planted"] = True
    baskets.loc[idx, "minutes"] += rng.integers(15, 30, 300)
    baskets.loc[idx, "removed"] = rng.integers(2, 5, 300)

    rule_list = list(zip(rules["antecedents"], rules["consequents"]))
    baskets["missing_partner"] = baskets["itemDescription"].apply(lambda x: has_missing_partner(x, rule_list))

    baskets["risk"] = 0
    baskets.loc[(baskets["minutes"] >= 20) & (baskets["size"] <= 3), "risk"] += 30
    baskets.loc[baskets["removed"] >= 2, "risk"] += 25
    baskets.loc[baskets["size"] < baskets["avg_size"] / 2, "risk"] += 20
    baskets.loc[baskets["missing_partner"], "risk"] += 10
    baskets.loc[baskets["visits"] == 1, "risk"] += 10

    baskets["decision"] = baskets["risk"].apply(decide)
    return baskets


@lru_cache(maxsize=1)
def knowledge():
    """Everything the agents know. Built once from the dataset, then reused."""
    df = load_data()
    baskets = make_baskets(df)
    rules = mine_rules(df)
    habits = baskets.groupby("Member_number").agg(avg_size=("size", "mean"), visits=("size", "count"))
    return {
        "df": df,
        "baskets": baskets,
        "rules": rules,
        "catalog": sorted(df["itemDescription"].unique()),
        "habits": habits.to_dict("index"),
    }


# =====================================================================
# Part B: the five agents
# =====================================================================

class BasketState(TypedDict, total=False):
    # what comes in
    receipt_text: str
    member: int          # 0 means a new customer
    minutes: int
    removed: int
    language: str
    # what the agents add
    lines: list          # Receipt Reader
    total: float
    items: list          # Product Matcher
    matches: list
    unknown: list
    suggestions: list    # Basket Miner
    missing_partner: bool
    risk: int            # Risk Scorer
    reasons: list
    decision: str
    advice: str          # Cashier Advisor
    advice_by: str


# ---------- Agent 1: Receipt Reader (data extraction with regex) ----------

# One receipt line looks like:  "2 x Whole Milk   Rs 440"
# group 1 = quantity (optional), group 2 = item name, group 3 = price (optional)
LINE_PATTERN = re.compile(r"^\s*(?:(\d+)\s*x\s+)?(.+?)\s*(?:(?:Rs\.?|PKR)\s*(\d+(?:\.\d+)?))?\s*$", re.IGNORECASE)
# Lines that are not items: "Total Rs 1270", "Subtotal ...", or a price on its own
SKIP_PATTERN = re.compile(r"^\s*(total|subtotal|rs\.?|pkr)\b", re.IGNORECASE)


def read_receipt(text):
    """Pull quantity, item name and price out of every line of a receipt."""
    lines = []
    for raw in text.splitlines():
        if not re.search(r"[A-Za-z]", raw) or SKIP_PATTERN.match(raw):
            continue                      # skip empty lines, "------" lines and totals
        qty, name, price = LINE_PATTERN.match(raw).groups()
        lines.append({"qty": int(qty or 1), "name": name.strip(), "price": float(price or 0)})
    return lines


def receipt_reader(state: BasketState):
    lines = read_receipt(state["receipt_text"])
    return {"lines": lines, "total": sum(line["price"] for line in lines)}


# ---------- Agent 2: Product Matcher (fuzzy matching with Levenshtein) ----------

def levenshtein(a, b):
    """How many single-letter edits turn word a into word b."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1,                # delete
                               current[j - 1] + 1,             # insert
                               previous[j - 1] + (ca != cb)))  # replace
        previous = current
    return previous[-1]


def similarity(a, b):
    """1.0 means the same spelling, 0.0 means nothing in common."""
    return 1 - levenshtein(a, b) / max(len(a), len(b), 1)


def match_product(name, catalog, threshold=0.7):
    """Find the catalog item whose spelling is closest to the typed name."""
    name = name.lower().strip()
    best = max(catalog, key=lambda item: similarity(name, item))
    score = similarity(name, best)
    return (best, score) if score >= threshold else (None, score)


def product_matcher(state: BasketState):
    catalog = knowledge()["catalog"]
    items, matches, unknown = [], [], []
    for line in state["lines"]:
        best, score = match_product(line["name"], catalog)
        if best is None:
            unknown.append(line["name"])
        else:
            matches.append({"typed": line["name"], "matched": best, "similarity": round(score, 2)})
            if best not in items:
                items.append(best)
    return {"items": items, "matches": matches, "unknown": unknown}


# ---------- Agent 3: Basket Miner (Apriori rules) ----------

def basket_miner(state: BasketState):
    items = set(state["items"])
    suggestions = []
    for row in knowledge()["rules"].itertuples():
        if row.antecedents <= items and not row.consequents <= items:
            suggestions.append({
                "has": ", ".join(sorted(row.antecedents)),
                "often_also": ", ".join(sorted(row.consequents)),
                "confidence": round(row.confidence, 2),
                "lift": round(row.lift, 2),
            })
    return {"suggestions": suggestions[:3], "missing_partner": len(suggestions) > 0}


# ---------- Agent 4: Risk Scorer (anomaly detection with points) ----------

def risk_scorer(state: BasketState):
    size = len(state["items"])
    habit = knowledge()["habits"].get(state.get("member", 0))
    score, reasons = 0, []

    if size == 0:
        return {"risk": 100, "decision": "Re-scan",
                "reasons": ["No known item could be read from the receipt"]}

    if state["minutes"] >= 20 and size <= 3:
        score += 30
        reasons.append(f"{state['minutes']} minutes in store but only {size} item(s) scanned")
    if state["removed"] >= 2:
        score += 25
        reasons.append(f"{state['removed']} items were scanned and then removed")
    if habit and size < habit["avg_size"] / 2:
        score += 20
        reasons.append(f"Much smaller than this customer's usual basket ({habit['avg_size']:.1f} items)")
    if state["missing_partner"]:
        score += 10
        reasons.append("An item that is often bought together with these is missing")
    if habit is None or habit["visits"] <= 1:
        score += 10
        reasons.append("New customer, no shopping history to compare with")

    decision = decide(score)
    result = {"risk": score, "reasons": reasons, "decision": decision}
    if decision == "Pass":
        result["advice"] = "This basket looks normal. Let the customer go."
        result["advice_by"] = "Risk Scorer"
    return result


def after_risk(state: BasketState):
    """The graph decides: only risky baskets go to the Cashier Advisor."""
    return "done" if state["decision"] == "Pass" else "advise"


# ---------- Agent 5: Cashier Advisor (LLM) ----------

def template_advice(state):
    """Used when no Gemini key is set, or when the model cannot be reached."""
    action = ("Please check one or two items against the receipt."
              if state["decision"] == "Spot check"
              else "Please scan the whole basket again.")
    return f"{action} Reason: {'; '.join(state['reasons'])}."


def cashier_advisor(state: BasketState):
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        return {"advice": template_advice(state), "advice_by": "template (no Gemini key set)"}

    prompt = (
        "You help a cashier at a self-scan supermarket.\n"
        f"Decision for this basket: {state['decision']} (risk score {state['risk']}).\n"
        f"Items scanned: {', '.join(state['items'])}.\n"
        f"Reasons: {'; '.join(state['reasons'])}.\n\n"
        f"Write two short sentences in {state.get('language', 'English')} telling the cashier "
        "what to do and why. Be polite. An unusual basket is not proof of theft, so never "
        "call the customer a thief. Use only the reasons given above."
    )
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        reply = ChatGoogleGenerativeAI(model=MODEL, google_api_key=key).invoke(prompt)
        text = reply.content if isinstance(reply.content, str) else "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in reply.content)
        return {"advice": text.strip(), "advice_by": f"Gemini ({MODEL})"}
    except Exception as error:
        return {"advice": template_advice(state),
                "advice_by": f"template (Gemini failed: {type(error).__name__})"}


# ---------- The network ----------

AGENTS = ["receipt_reader", "product_matcher", "basket_miner", "risk_scorer", "cashier_advisor"]


def build_graph():
    graph = StateGraph(BasketState)
    graph.add_node("receipt_reader", receipt_reader)
    graph.add_node("product_matcher", product_matcher)
    graph.add_node("basket_miner", basket_miner)
    graph.add_node("risk_scorer", risk_scorer)
    graph.add_node("cashier_advisor", cashier_advisor)

    graph.add_edge(START, "receipt_reader")
    graph.add_edge("receipt_reader", "product_matcher")
    graph.add_edge("product_matcher", "basket_miner")
    graph.add_edge("basket_miner", "risk_scorer")
    graph.add_conditional_edges("risk_scorer", after_risk, {"advise": "cashier_advisor", "done": END})
    graph.add_edge("cashier_advisor", END)
    return graph.compile()


if __name__ == "__main__":
    receipt = "2 x Whole Mlk  Rs 440\nYoghurt  Rs 180\nsausage  Rs 650"
    start = {"receipt_text": receipt, "member": 1000, "minutes": 28, "removed": 3, "language": "English"}
    for step in build_graph().stream(start, stream_mode="updates"):
        for agent, output in step.items():
            print(f"\n[{agent}]")
            for key, value in output.items():
                print(f"  {key}: {value}")
