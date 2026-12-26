# Smart Retail

Five AI agents check a self-scan shopping basket and tell the cashier what to do:
**pass**, **spot check** or **re-scan**, with the reason.

**Live: [smartretails.vercel.app](https://smartretails.vercel.app)** · Streamlit app: [smartretails.streamlit.app](https://smartretails.streamlit.app)

A Data Mining course project. Customers scan items on their phone while they shop.
Instead of re-scanning every trolley, the cashier is told which baskets need a check.

## The five agents

```
receipt -> Receipt Reader -> Product Matcher -> Basket Miner -> Risk Scorer --- pass ---> done
                                                                    |
                                                                    +--- risky ---> Cashier Advisor
```

| Agent | Job | Technique |
|---|---|---|
| Receipt Reader | Reads quantity, item and price from receipt text | Data extraction with regex |
| Product Matcher | Fixes spelling and finds the product name | Levenshtein distance |
| Basket Miner | Finds what is often bought with these items | Apriori association rules |
| Risk Scorer | Gives points for unusual signs | Simple anomaly rules |
| Cashier Advisor | Writes a polite message for the cashier | LLM (Gemini) |

The agents are nodes of a LangGraph graph. After the Risk Scorer the graph picks a path:
a basket that passes stops there, a risky basket goes on to the Cashier Advisor.

## The risk score

| Sign | Points |
|---|---|
| 20 minutes or more in store, but 3 items or fewer | +40 |
| 2 or more items scanned and then removed | +30 |
| Less than half of this customer's usual basket | +20 |

30 or more = spot check. 60 or more = re-scan. Otherwise pass.

## The dataset

[Groceries dataset](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset) from Kaggle:
38,765 purchases, 3,898 customers, 167 products. Cleaning: dates were in two formats
and 759 rows were duplicates.

## Limits

- An unusual basket is not proof of theft. The app only says "check".
- We have no real theft data, so the points are our own choice and we make no accuracy claim.
- "Minutes in store" and "items removed" are typed into the app. The dataset does not have them.
- The Apriori rules are weak (best lift 1.33).

## Files

| File | What it is |
|---|---|
| `analysis.ipynb` | The working, step by step (12 cells) |
| `agents.py` | The five agents and the LangGraph graph |
| `app.py` | The Streamlit app |
| `data/groceries.csv` | The dataset |
| `web/` | The landing page on Vercel |

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

Gemini is optional. Without a key the Cashier Advisor uses a fixed text. To turn it on,
put `GOOGLE_API_KEY = "your key"` in Streamlit **Settings → Secrets**.
