"""
Smart Retail - five agents check one self-scan shopping basket.

Receipt Reader -> Product Matcher -> Basket Miner -> Risk Scorer -> Cashier Advisor
                                                         |
                                             a "Pass" basket stops here
"""

import os
import re
from typing import TypedDict

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI


# ---------- Learn from the dataset (same steps as analysis.ipynb) ----------

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data", "groceries.csv"))
df["Date"] = pd.to_datetime(df["Date"].str.replace("/", "-"), format="%d-%m-%Y")
df = df.drop_duplicates()

CATALOG = sorted(df["itemDescription"].unique())          # the 167 product names

# one basket = one customer on one day
baskets = df.groupby(["Member_number", "Date"])["itemDescription"].apply(list).reset_index()
baskets["size"] = baskets["itemDescription"].apply(len)
USUAL_SIZE = baskets.groupby("Member_number")["size"].mean().to_dict()

# Apriori rules: which items are bought together
customer_items = df.groupby("Member_number")["itemDescription"].apply(set)
encoder = TransactionEncoder()
onehot = pd.DataFrame(encoder.fit_transform(customer_items), columns=encoder.columns_)
frequent = apriori(onehot, min_support=0.05, use_colnames=True)
RULES = association_rules(frequent, metric="lift", min_threshold=1.2)
RULES = RULES[RULES["confidence"] >= 0.3].sort_values("lift", ascending=False)


# ---------- What the agents pass to each other ----------

class Basket(TypedDict, total=False):
    receipt: str        # typed in the app
    member: int
    minutes: int
    removed: int
    lines: list         # added by Receipt Reader
    matches: list       # added by Product Matcher
    items: list
    suggestions: list   # added by Basket Miner
    risk: int           # added by Risk Scorer
    points: list        # points of each sign found
    reasons: list       # reason of each sign found
    decision: str
    advice: str         # added by Cashier Advisor
    written_by: str


# ---------- Agent 1: Receipt Reader (data extraction with regex) ----------

# "2 x Whole Milk  Rs 440"  ->  quantity (optional), name, price (optional)
LINE = re.compile(r"^(?:(\d+)\s*x\s+)?(.+?)(?:\s+Rs\.?\s*([\d.]+))?$", re.IGNORECASE)


def receipt_reader(state: Basket):
    lines = []
    for text in state["receipt"].splitlines():
        found = LINE.match(text.strip())
        if found and not text.strip().lower().startswith("total"):
            qty, name, price = found.groups()
            lines.append({"qty": int(qty or 1), "name": name, "price": float(price or 0)})
    return {"lines": lines}


# ---------- Agent 2: Product Matcher (fuzzy matching with Levenshtein) ----------

def levenshtein(a, b):
    """How many single-letter edits turn word a into word b."""
    previous = list(range(len(b) + 1))
    for i, letter_a in enumerate(a, start=1):
        current = [i]
        for j, letter_b in enumerate(b, start=1):
            current.append(min(previous[j] + 1,                            # delete
                               current[j - 1] + 1,                         # insert
                               previous[j - 1] + (letter_a != letter_b)))  # replace
        previous = current
    return previous[-1]


def similarity(a, b):
    """1.0 = same spelling, 0.0 = nothing in common."""
    return 1 - levenshtein(a, b) / max(len(a), len(b))


def product_matcher(state: Basket):
    matches, items = [], []
    for line in state["lines"]:
        typed = line["name"].lower()
        best = max(CATALOG, key=lambda product: similarity(typed, product))
        score = round(similarity(typed, best), 2)
        if score >= 0.7:
            matches.append({"typed": line["name"], "matched": best, "similarity": score})
            items.append(best)
        else:
            matches.append({"typed": line["name"], "matched": "not found", "similarity": score})
    return {"matches": matches, "items": sorted(set(items))}


# ---------- Agent 3: Basket Miner (Apriori rules) ----------

def basket_miner(state: Basket):
    have = set(state["items"])
    suggestions = []
    for rule in RULES.itertuples():
        if rule.antecedents <= have and not rule.consequents <= have:
            suggestions.append({"customer has": ", ".join(sorted(rule.antecedents)),
                                "often also buys": ", ".join(sorted(rule.consequents)),
                                "confidence": round(rule.confidence, 2),
                                "lift": round(rule.lift, 2)})
    return {"suggestions": suggestions[:3]}


# ---------- Agent 4: Risk Scorer (three signs, points for each) ----------

def risk_scorer(state: Basket):
    size = len(state["items"])
    usual = USUAL_SIZE.get(state["member"])
    if size == 0:
        return {"risk": 100, "decision": "Re-scan", "points": [100],
                "reasons": ["No known item could be read from the receipt"]}

    signs = []      # each sign found: (points, reason)
    if state["minutes"] >= 20 and size <= 3:
        signs.append((40, f"{state['minutes']} minutes in store but only {size} item(s) scanned"))
    if state["removed"] >= 2:
        signs.append((30, f"{state['removed']} items were scanned and then removed"))
    if usual and size < usual / 2:
        signs.append((20, f"Much smaller than this customer's usual basket ({usual:.1f} items)"))

    risk = sum(points for points, reason in signs)
    decision = "Re-scan" if risk >= 60 else "Spot check" if risk >= 30 else "Pass"
    return {"risk": risk, "decision": decision,
            "points": [points for points, reason in signs],
            "reasons": [reason for points, reason in signs]}


def after_risk(state: Basket):
    """The graph decides: only risky baskets go to the Cashier Advisor."""
    return "done" if state["decision"] == "Pass" else "advise"


# ---------- Agent 5: Cashier Advisor (LLM, Gemini) ----------

def cashier_advisor(state: Basket):
    reasons = "; ".join(state["reasons"])
    fixed_text = f"{state['decision']}: {reasons}."
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        return {"advice": fixed_text, "written_by": "fixed text (no Gemini key)"}

    prompt = (f"You help a cashier at a self-scan supermarket. Decision for this basket: "
              f"{state['decision']}. Reasons: {reasons}. Write two short, polite sentences telling "
              f"the cashier what to do and why. An unusual basket is not proof of theft, so never "
              f"call the customer a thief. Use only the reasons given.")
    try:
        reply = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=key).invoke(prompt)
        return {"advice": reply.text.strip(), "written_by": "Gemini"}
    except Exception:
        return {"advice": fixed_text, "written_by": "fixed text (Gemini did not answer)"}


# ---------- The network (LangGraph) ----------

def build_graph():
    graph = StateGraph(Basket)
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
