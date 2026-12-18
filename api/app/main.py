"""
app/main.py
H&M Customer Churn Prediction — FastAPI Entry Point (20-Feature Model)
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, validator
import traceback
import os

from app.model import load_model, predict, get_model, FEATURE_COLS

# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="H&M Customer Churn Prediction API",
    description=(
        "Production ML API for predicting customer churn probability.\n\n"
        "Built on the H&M Personalised Fashion dataset.\n"
        "Model: Random Forest Classifier — 20 engineered features."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files ─────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Startup ──────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    print("[STARTUP] Loading model...")
    load_model()
    print("[STARTUP] Ready.")


# ── Pydantic Schemas ─────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """
    20 input features for churn prediction.
    Order here matches FEATURE_COLS in model.py and the training notebook exactly.
    """

    # ── From transactions ────────────────────────────────────────────────
    total_transactions: int = Field(
        ..., ge=0,
        description="Total number of purchases made by the customer"
    )
    total_spend: float = Field(
        ..., ge=0.0,
        description="Cumulative spend amount across all transactions"
    )
    avg_spend_per_txn: float = Field(
        ..., ge=0.0,
        description="Average spend per transaction"
    )
    unique_articles: int = Field(
        ..., ge=0,
        description="Number of unique articles purchased"
    )
    customer_tenure_days: int = Field(
        ..., ge=0,
        description="Days from first purchase to observation end date"
    )
    purchase_trend_pct: float = Field(
        ...,
        description="% change in transactions H1 → H2. Negative = declining activity"
    )
    online_purchase_ratio: float = Field(
        ..., ge=0.0, le=1.0,
        description="Fraction of purchases made online (0.0 = all in-store, 1.0 = all online)"
    )
    avg_days_between_purchases: float = Field(
        ..., ge=0.0,
        description="Average gap in days between consecutive purchases"
    )
    max_gap_days: int = Field(
        ..., ge=0,
        description="Longest gap between any two consecutive purchases in days"
    )
    is_repeat_buyer: int = Field(
        ..., ge=0, le=1,
        description="1 if the customer purchased more than once, else 0"
    )

    # ── From customers ───────────────────────────────────────────────────
    club_status_enc: int = Field(
        ...,
        description="Club membership: ACTIVE=2, PRE-CREATE=1, LEFT CLUB=0, unknown=-1"
    )
    news_freq_enc: int = Field(
        ..., ge=0, le=2,
        description="Fashion news frequency: Regularly=2, Monthly=1, NONE=0"
    )
    age_group_enc: int = Field(
        ..., ge=0, le=5,
        description="Age group: unknown=0, 16-25=1, 26-35=2, 36-50=3, 51-65=4, 65+=5"
    )
    is_active: int = Field(
        ..., ge=0, le=1,
        description="Customer active flag: 1=active, 0=inactive"
    )
    has_fashion_news: int = Field(
        ..., ge=0, le=1,
        description="Subscribed to fashion news: 1=yes, 0=no"
    )
    engagement_score: int = Field(
        ..., ge=0, le=6,
        description="Composite engagement: club_status(0-2) + news_freq(0-2) + is_active(0-1) + has_fashion_news(0-1)"
    )

    # ── From articles ────────────────────────────────────────────────────
    top_product_group_enc: int = Field(
        ..., ge=0,
        description="Label-encoded most-purchased product group"
    )
    top_index_group_enc: int = Field(
        ..., ge=0,
        description="Label-encoded index group (e.g. Ladieswear, Menswear, Sport)"
    )
    category_diversity: int = Field(
        ..., ge=0,
        description="Number of distinct product groups purchased"
    )
    product_type_diversity: int = Field(
        ..., ge=0,
        description="Number of distinct product types purchased"
    )

    @validator("online_purchase_ratio")
    def ratio_must_be_valid(cls, v):
        if not (0.0 <= v <= 1.0):
            raise ValueError("online_purchase_ratio must be between 0.0 and 1.0")
        return v

    class Config:
        schema_extra = {
            "example": {
                "total_transactions":        8,
                "total_spend":               420.50,
                "avg_spend_per_txn":         52.56,
                "unique_articles":           14,
                "customer_tenure_days":      548,
                "purchase_trend_pct":        -40.0,
                "online_purchase_ratio":     0.625,
                "avg_days_between_purchases": 52.3,
                "max_gap_days":              110,
                "is_repeat_buyer":           1,
                "club_status_enc":           2,
                "news_freq_enc":             1,
                "age_group_enc":             2,
                "is_active":                 1,
                "has_fashion_news":          0,
                "engagement_score":          4,
                "top_product_group_enc":     3,
                "top_index_group_enc":       1,
                "category_diversity":        4,
                "product_type_diversity":    7,
            }
        }


class PredictResponse(BaseModel):
    churn_probability:     float
    churn_probability_pct: float
    churn_predicted:       int
    risk_level:            str
    risk_color:            str
    recommended_action:    str
    model_mode:            str
    top_churn_factors:     list


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    """Serve the H&M branded frontend dashboard."""
    return FileResponse("static/index.html")


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict customer churn probability",
    tags=["Prediction"],
)
async def predict_churn(payload: PredictRequest):
    """
    Submit 20 customer features and receive a churn prediction.

    **Risk tiers:**
    - **Low** (0–30%) — no action needed
    - **Medium** (30–55%) — re-engagement email sequence
    - **High** (55–75%) — targeted campaign within 48 hours
    - **Critical** (75–100%) — immediate personal outreach today
    """
    try:
        result = predict(payload.dict())
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get(
    "/health",
    summary="API health check",
    tags=["System"],
)
async def health():
    """Returns API health status, model load status, and feature count."""
    m = get_model()
    return {
        "status":         "healthy",
        "model_loaded":   m is not None,
        "model_type":     type(m).__name__ if m else "demo_heuristic",
        "feature_count":  len(FEATURE_COLS),
        "feature_list":   FEATURE_COLS,
    }


@app.get(
    "/features",
    summary="List all 20 required input features",
    tags=["System"],
)
async def features():
    """Returns all 20 features the model expects, grouped by their data source."""
    return {
        "total_features": len(FEATURE_COLS),
        "groups": {
            "from_transactions": FEATURE_COLS[0:10],
            "from_customers":    FEATURE_COLS[10:16],
            "from_articles":     FEATURE_COLS[16:20],
        },
        "dropped_from_v1": [
            "first_half_txns",
            "second_half_txns",
            "total_online_txns",
            "total_instore_txns",
            "postal_freq_enc",
            "top_department_enc",
        ],
    }


# ── Dev entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)