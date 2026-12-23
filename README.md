# Smart Retail

Five AI agents check a self-scan shopping basket and tell the cashier what to do:
**pass**, **spot check** or **re-scan**, with the reason.

**Live: [smartretails.vercel.app](https://smartretails.vercel.app)** · Streamlit app: [jawadretail.streamlit.app](https://jawadretail.streamlit.app)

A Data Mining course project. It is the AI part of a Scan & Go shopping idea: customers
scan items on their phone, and instead of re-scanning every trolley, the cashier is told
which baskets need a check.

---

## The agent network

```
receipt ──► Receipt Reader ──► Product Matcher ──► Basket Miner ──► Risk Scorer ──┬── pass ──► done
                                                                                  │
                                                                                  └── risky ──► Cashier Advisor
```

| Agent | Job | Technique |
|---|---|---|
| **Receipt Reader** | Reads quantity, item and price from receipt text | Data extraction with regex |
| **Product Matcher** | Fixes spelling and maps names to the catalog | Levenshtein distance |
| **Basket Miner** | Finds what is usually bought with these items | Apriori association rules |
| **Risk Scorer** | Scores how unusual the basket is | Anomaly detection with points |
| **Cashier Advisor** | Writes the advice for the cashier | LLM (Gemini) |

The agents are nodes of a [LangGraph](https://github.com/langchain-ai/langgraph) graph.
After the Risk Scorer the graph picks a path: a basket that passes stops there, and only
a risky basket is sent to the LLM.

## The risk score

| Sign | Points | Comes from |
|---|---|---|
| 20+ minutes in store, 3 or fewer items | 30 | simulated |
| 2 or more items removed after scanning | 25 | simulated |
| Less than half the customer's usual basket size | 20 | real data |
| A partner item from an Apriori rule is missing | 10 | real data |
| Customer has only one visit | 10 | real data |

0 to 30 points is **Pass**, 31 to 60 is **Spot check**, above 60 is **Re-scan**.

## Results

| | |
|---|---|
| Rows in the dataset | 38,765 (38,006 after removing 759 duplicates) |
| Customers / items / baskets | 3,898 / 167 / 14,963 |
| Apriori | 165 frequent itemsets, 26 rules, best lift 1.33 |
| Decisions | 14,566 pass, 337 spot check, 60 re-scan |
| Planted baskets caught | 280 of 300 |
| False alarms | 117 normal baskets |

## What is real and what is simulated

The shopping data is real. Time in store, removed items and the 300 suspicious baskets
are **simulated**, because no public dataset has them. We planted the suspicious baskets
and wrote the scoring rules ourselves, so "280 of 300" shows that the method runs. It is
not a measure of how well it would catch real theft.

Other limits:

- An unusual basket is not proof of theft, so the app only ever says "check".
- The point values are our own choice, not learned from a real store.
- The Apriori rules are weak (best lift 1.33). Baskets of one day have only 2 to 3 items,
  so the rules are mined on each customer's whole history.
- 15,256 dates came as `5/1/2015` instead of `21-07-2015`. Both are read as day-month-year.

## Files

| File | What it is |
|---|---|
| `analysis.ipynb` | The whole method step by step, with outputs and plots |
| `agents.py` | Data mining functions and the LangGraph agent network |
| `app.py` | The Streamlit app |
| `data/groceries.csv` | The dataset |
| `web/` | The landing page on Vercel |

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

Python 3.12. The app works without any key. To let Gemini write the cashier's advice,
set `GOOGLE_API_KEY` as an environment variable, or in Streamlit Cloud under
**Settings → Secrets**:

```
GOOGLE_API_KEY = "your key"
```

Without a key the Cashier Advisor uses a fixed template and says so on screen.

## Dataset

[Groceries dataset](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset) by
Heeral Dedhia on Kaggle (GPL 2).
