"""
app/model.py
H&M Customer Churn Prediction
"""

import os
import joblib
import numpy as np
import pandas as pd

# ── Paths — relative, works on any machine ──────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH   = os.path.join(BASE_DIR, "model.pkl")

# ── Feature columns ─────────────
# Any change here must also be reflected in main.py (PredictRequest) and
# in the Jupyter notebook FEATURE_COLS list. Order is critical.
FEATURE_COLS = [
    # ── From transactions ─────────────────────────────────────────────────
    'total_transactions',           # Total number of purchases
    'total_spend',                  # Cumulative spend amount
    'avg_spend_per_txn',            # Average spend per transaction
    'unique_articles',              # Number of unique articles purchased
    'customer_tenure_days',         # Days from first purchase to observation end
    'purchase_trend_pct',           # % change H1→H2 (negative = declining)
    'online_purchase_ratio',        # Fraction of purchases online (0–1)
    'avg_days_between_purchases',   # Average gap in days between purchases
    'max_gap_days',                 # Longest gap between purchases in days
    'is_repeat_buyer',              # 1 if bought more than once, else 0
    # ── From customers ────────────────────────────────────────────────────
    'club_status_enc',              # ACTIVE=2, PRE-CREATE=1, LEFT CLUB=0, unknown=-1
    'news_freq_enc',                # Regularly=2, Monthly=1, NONE=0
    'age_group_enc',                # 16-25=1, 26-35=2, 36-50=3, 51-65=4, 65+=5, unknown=0
    'is_active',                    # Active customer flag: 1=active, 0=inactive
    'has_fashion_news',             # Fashion news subscription: 1=yes, 0=no
    'engagement_score',             # club(0-2) + news(0-2) + active(0-1) + fn(0-1)
    # ── From articles ─────────────────────────────────────────────────────
    'top_product_group_enc',        # Label-encoded top product group purchased
    'top_index_group_enc',          # Label-encoded index group (Ladieswear/Menswear etc.)
    'category_diversity',           # Distinct product groups purchased
    'product_type_diversity',       # Distinct product types purchased
]

# ── Defining Global model state ───────────────────────────────────────────────────────
_model = None


def load_model() -> None:
    global _model

    print(f"[STARTUP] Looking for model at: {MODEL_PATH}")

    if not os.path.exists(MODEL_PATH):
        print(f"[WARNING] model.pkl not found.")
        print(f"[WARNING] Expected at: {MODEL_PATH}")
        print(f"[WARNING] Running in DEMO mode — predictions are heuristic only.")
        print(f"[WARNING] Train your 20-feature model and copy model.pkl here.")
        _model = None
        return

    _model = joblib.load(MODEL_PATH)
    print(f"[OK] Model loaded  : {type(_model).__name__}")
    print(f"[OK] Features in model : {_model.n_features_in_}")

    # Verifying feature count
    if _model.n_features_in_ != len(FEATURE_COLS):
        print(f"[ERROR] Feature mismatch!")
        print(f"        model.pkl expects : {_model.n_features_in_} features")
        print(f"        FEATURE_COLS has  : {len(FEATURE_COLS)} features")
        print(f"        Did you retrain the model after pruning to 20 features?")
        _model = None
        return

    # Verifying feature names if stored inside the model
    if hasattr(_model, 'feature_names_in_'):
        stored = list(_model.feature_names_in_)
        if stored != FEATURE_COLS:
            print(f"[ERROR] Feature name/order mismatch!")
            for i, (a, b) in enumerate(zip(FEATURE_COLS, stored)):
                if a != b:
                    print(f"        Index {i}: model has '{b}', code has '{a}'")
            _model = None
            return

    print(f"[OK] Feature names and order verified ✅")
    print(f"[OK] Model is ready for live predictions.")


def get_model():
    return _model


def predict(input_data: dict) -> dict:
    """
    Returns
    -------
    dict containing:
        churn_probability       float  [0, 1]
        churn_probability_pct   float  percentage e.g. 53.6
        churn_predicted         int    0 = retained, 1 = churned
        risk_level              str    Low / Medium / High / Critical
        risk_color              str    hex colour string
        recommended_action      str    plain-English business action
        model_mode              str    'live' or 'demo'
        top_churn_factors       list   top 5 features by importance
    """
    # Validating all 20 required fields are present
    missing = [f for f in FEATURE_COLS if f not in input_data]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    # Building DataFrame in the exact training column order
    df = pd.DataFrame([{col: input_data[col] for col in FEATURE_COLS}])

    # Predictions for the features
    if _model is not None:
        prob         = float(_model.predict_proba(df)[0][1])
        top_factors  = _get_top_factors(5)
        mode         = "live"
    else:
        prob         = _demo_heuristic(input_data)
        top_factors  = []
        mode         = "demo"

    predicted = int(prob >= 0.5)
    risk      = _classify_risk(prob)

    return {
        "churn_probability":     round(prob, 4),
        "churn_probability_pct": round(prob * 100, 1),
        "churn_predicted":       predicted,
        "risk_level":            risk["level"],
        "risk_color":            risk["color"],
        "recommended_action":    risk["action"],
        "model_mode":            mode,
        "top_churn_factors":     top_factors,
    }


# ── Internal helpers ─────────────────────────────────────────────────────────
def _get_top_factors(n: int = 5) -> list:
    """Returns the top N features by importance from the trained model."""
    if _model is None or not hasattr(_model, 'feature_importances_'):
        return []
    paired = sorted(
        zip(FEATURE_COLS, _model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )
    return [
        {
            "feature":        feat,
            "importance":     round(float(imp), 4),
            "importance_pct": round(float(imp) * 100, 1),
        }
        for feat, imp in paired[:n]
        if imp > 0
    ]


def _classify_risk(prob: float) -> dict:
    """Maps a churn probability to a business risk tier."""
    if prob >= 0.75:
        return {
            "level":  "Critical",
            "color":  "#E50010",
            "action": "Immediate personal outreach required — send an exclusive member retention offer today.",
        }
    elif prob >= 0.55:
        return {
            "level":  "High",
            "color":  "#F97316",
            "action": "Send a targeted loyalty campaign within 48 hours.",
        }
    elif prob >= 0.30:
        return {
            "level":  "Medium",
            "color":  "#EAB308",
            "action": "Add to automated re-engagement email sequence.",
        }
    else:
        return {
            "level":  "Low",
            "color":  "#22C55E",
            "action": "No immediate action needed — continue standard marketing cadence.",
        }


def _demo_heuristic(d: dict) -> float:
    """
    Rough score used only when no model.pkl is loaded (demo mode).
    Based on the most impactful features in the 20-feature set.
    """
    score = 0.0
    # purchase_trend_pct — declining trend signals churn
    trend = d.get("purchase_trend_pct", 0)
    score += max(-trend / 200, 0) * 0.30
    # customer_tenure_days — newer customers churn more
    tenure = d.get("customer_tenure_days", 365)
    score += max((365 - tenure) / 365, 0) * 0.20
    # max_gap_days — long gaps signal disengagement
    score += min(d.get("max_gap_days", 0) / 500, 0.20)
    # avg_days_between_purchases
    score += min(d.get("avg_days_between_purchases", 0) / 400, 0.15)
    # club status
    if d.get("club_status_enc", 2) == 0:
        score += 0.10
    # one-time buyer
    if d.get("total_transactions", 10) < 3:
        score += 0.05
    return round(min(score, 0.99), 4)