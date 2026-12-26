# Smart Retail

Five AI agents check a self-scan shopping basket and tell the cashier what to do:
**pass**, **spot check** or **re-scan**, with the reason.

A Data Mining course project. Customers scan items on their phone while they shop.
The cashier does not scan every basket again. The agents say which baskets need a check.

## Links

| What | Link |
|---|---|
| App (Streamlit) | [smartretails.streamlit.app](https://smartretails.streamlit.app) |
| Website | [smartretails.vercel.app](https://smartretails.vercel.app) |
| Short animated video | [smartretails.vercel.app/explainer.html](https://smartretails.vercel.app/explainer.html) |

## The agent network

![Network diagram: the basket goes through Receipt Reader, Product Matcher, Basket Miner and Risk Scorer. A basket that passes ends there. A risky basket goes on to the Cashier Advisor.](web/network.svg)

| # | Agent | Job | Technique |
|---|---|---|---|
| 1 | Receipt Reader | Reads quantity, item and price from the receipt text | Data extraction with regex |
| 2 | Product Matcher | Fixes spelling and finds the product name | Levenshtein distance |
| 3 | Basket Miner | Finds what is often bought with these items | Apriori association rules |
| 4 | Risk Scorer | Gives points for unusual signs | Simple anomaly rules |
| 5 | Cashier Advisor | Writes a polite message for the cashier | LLM (Gemini) |

The agents are nodes in a LangGraph graph. After the Risk Scorer the graph picks a path:
a basket that passes stops there, and a risky basket goes on to the Cashier Advisor.

## The risk score

| Sign | Points |
|---|---|
| 20 minutes or more in the store, but 3 items or fewer | +40 |
| 2 or more items scanned and then removed | +30 |
| Less than half of this customer's usual basket | +20 |

| Score | Decision |
|---|---|
| Below 30 | Pass |
| 30 to 59 | Spot check |
| 60 or more | Re-scan |

## The datasets

[Groceries dataset](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset) from Kaggle:
38,765 purchases, 3,898 customers, 167 products.

Cleaning: the dates were in two formats, and 759 rows were duplicates.
After cleaning there are 38,006 rows and 14,963 baskets.

A second file, `data/basket_trips.csv`, has 20,000 shopping trips with the bill and the time in store.
These trips are **simulated** (made by a script from a real shop's product list).
The notebook uses them in Step 6 to find three shopper groups with K-Means: quick trip, normal shop and big shop.

## Limits

- An unusual basket is not proof of theft. The app only says "check".
- We have no real theft data. We chose the points ourselves and make no accuracy claim.
- "Minutes in store" and "items removed" are typed into the app. The dataset does not have them.
- The Apriori rules are weak (best lift 1.33).

## Files

| File | What it is |
|---|---|
| `analysis.ipynb` | The working, step by step (16 cells) |
| `agents.py` | The five agents and the LangGraph graph |
| `app.py` | The Streamlit app (one page) |
| `data/groceries.csv` | The Kaggle dataset |
| `data/basket_trips.csv` | 20,000 simulated shopping trips (used for K-Means) |
| `requirements.txt` | The libraries |
| `web/` | The website and the animated video (hosted on Vercel) |

## Run it on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

Gemini is optional. Without a key, the Cashier Advisor writes a fixed text instead.
To turn Gemini on, put this line in the file `.streamlit/secrets.toml` on your computer,
or in **Settings → Secrets** on Streamlit Cloud:

```
GOOGLE_API_KEY = "your key"
```

Never put the key in the code or on GitHub.
