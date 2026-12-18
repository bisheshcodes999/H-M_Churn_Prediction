# H&M Customer Churn Prediction

An end-to-end machine learning project that estimates how likely an H&M customer is to stop buying. It goes from 31.8 million raw transactions to a Random Forest model served through a FastAPI app with a web dashboard.

> Educational project. Not affiliated with or endorsed by H&M.

## What it does

Enter 20 features about a customer and the app returns a churn probability, a risk level and a suggested action.

| Risk level | Probability | Suggested action |
|---|---|---|
| Low | under 30% | Standard marketing |
| Medium | 30% to 55% | Re-engagement emails |
| High | 55% to 75% | Targeted campaign within 48 hours |
| Critical | 75% and over | Personal outreach |

## Data

Real H&M data from the Kaggle competition [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data). **The datasets are not included in this repository** because of their size. See [data/README.md](data/README.md) for the expected layout.

| Table | Rows after cleaning | Contents |
|---|---|---|
| Transactions | 31,788,324 | Purchases from 2018-09-20 to 2020-09-22 |
| Customers | 1,371,980 | Age group, club membership, news preferences |
| Articles | 105,514 | Product catalogue |

## Approach

1. **Explore** customers and transactions: demographics, sales channels, prices and trends.
2. **Label** a customer as churned if they made no purchase in the last 180 days of the data. This gives 45.5% churned out of 1,362,281 customers.
3. **Engineer 20 features**, one row per customer: 10 from transactions, 6 from customers, 4 from articles.
4. **Train** a Random Forest (100 trees, max depth 10, balanced class weights) on an 80/20 stratified split.
5. **Serve** the model with FastAPI and an HTML dashboard.

## Results

On 272,457 held-out customers:

| Metric | Score |
|---|---|
| Accuracy | 0.948 |
| ROC-AUC | 0.990 |
| Precision (churned) | 0.99 |
| Recall (churned) | 0.90 |

**These scores are optimistic. Please read the next section.**

## Known limitations

- **Target leakage.** Features and label are calculated over the same period, so some features partly reveal the answer. For example, customers whose first purchase was within the last 180 days can never be labelled churned, and all 367,203 customers with no purchases in the second half of the data are labelled churned. The model mostly recognises customers who have *already* lapsed, so it would score lower at predicting *future* churn.
- **Encoding bug.** The category mappings expect values such as `ACTIVE`, but the cleaned data contains `active`. As a result, `club_status_enc` and `news_freq_enc` are constant, and some age groups are encoded as unknown. The model learned nothing from club status or news frequency.
- **Explanations are global.** The "top churn factors" are the model's overall feature importances, not reasons specific to one customer.

## Next steps

- Build features only from purchases before a cutoff date, then predict churn in the 180 days after it
- Fix the category mappings and retrain
- Compare with a simple baseline such as logistic regression
- Add per-customer explanations (for example SHAP)

## Project structure

```
hm-churn-prediction/
├── api/                      FastAPI app
│   ├── app/main.py           Routes and input validation
│   ├── app/model.py          Model loading and prediction
│   ├── static/index.html     Dashboard
│   ├── model.pkl             Trained Random Forest
│   ├── encoders.pkl          Label encoders for article features
│   ├── requirements.txt
│   └── Dockerfile
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_random_forest_model.ipynb
├── docs/                     System documentation and Databricks SQL queries
├── data/                     Download instructions only
└── requirements-notebooks.txt
```

## Run the app

Needs Python 3.11. The trained model is included, so no dataset is required.

```bash
git clone https://github.com/bisheshcodes999/hm-churn-prediction.git
cd hm-churn-prediction/api
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

| Page | Address |
|---|---|
| Dashboard | http://localhost:8000 |
| Interactive API docs | http://localhost:8000/docs |
| Health check | http://localhost:8000/health |

Or with Docker, from the `api` folder:

```bash
docker build -t hm-churn-api .
docker run -p 8000:8000 hm-churn-api
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | Predict churn for one customer |
| GET | `/features` | List the 20 input features |
| GET | `/health` | Check that the model is loaded |

## Tech stack

Python, pandas, scikit-learn, Matplotlib, Seaborn, FastAPI, Docker, Databricks SQL

## Author

**Bishesh Pandey** · [GitHub](https://github.com/bisheshcodes999)
