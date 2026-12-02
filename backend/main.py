"""
FastAPI backend for the Phishing & Malicious URL Detection website.

Endpoints:
  POST /api/check-url   -> classify a URL, cache + log it, return explanation
  GET  /api/history      -> recent scans (for the dashboard table)
  GET  /api/stats        -> aggregate stats (for the dashboard charts)
  GET  /api/health        -> liveness + model metadata

Also serves the static frontend (frontend/static) and index.html so the
whole app is a single process: `uvicorn main:app`.
"""

import json
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone, timedelta

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import func, desc

from feature_extraction import extract_features, FEATURE_NAMES
from database import init_db, get_session, ScanRecord

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

app = FastAPI(title="Phishing & Malicious URL Detector", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Load model + metadata at startup
# ---------------------------------------------------------------------------
model = joblib.load(MODEL_DIR / "best_model.joblib")
with open(MODEL_DIR / "metrics.json") as f:
    MODEL_METRICS = json.load(f)
with open(MODEL_DIR / "feature_importance.json") as f:
    GLOBAL_IMPORTANCE = json.load(f)

SELECTED_MODEL_NAME = MODEL_METRICS["selected_model"]

try:
    explainer = shap.TreeExplainer(model)
    SHAP_AVAILABLE = True
except Exception:
    explainer = None
    SHAP_AVAILABLE = False

# simple in-memory cache: url_hash -> (result_dict, expiry_epoch)
_CACHE: dict[str, tuple[dict, float]] = {}
CACHE_TTL_SECONDS = 60 * 30  # 30 minutes

init_db()

# Human-readable explanation templates. Binary/flag features get a pair of
# templates -- (meaning when value=1, meaning when value=0) -- since whether
# that pushes the verdict toward "safe" or "malicious" depends on the sign
# of the SHAP impact, not just the feature name. Continuous features get a
# single template since "unusually high X" is informative either way.
FEATURE_EXPLAIN_BINARY = {
    "has_ip_host": (
        "The domain is a raw IP address instead of a name — a strong phishing signal.",
        "The domain is a proper hostname, not a raw IP address.",
    ),
    "is_shortener": (
        "The URL uses a link-shortening service, which can hide the real destination.",
        "The URL does not rely on a link-shortening service.",
    ),
    "brand_in_subdomain_or_path": (
        "A known brand name appears in the subdomain/path — a classic impersonation trick.",
        "No known brand name was found embedded in the subdomain/path.",
    ),
    "uses_https": (
        "The site uses HTTPS encryption — a positive trust signal.",
        "The site does not use HTTPS encryption — a risk signal.",
    ),
    "has_punycode": (
        "The domain uses punycode (xn--), often used to spoof lookalike characters.",
        "The domain does not use punycode encoding.",
    ),
    "has_port": (
        "The URL explicitly specifies a non-standard port, which is unusual for legitimate sites.",
        "The URL does not specify a non-standard port.",
    ),
    "has_double_slash_redirect": (
        "The URL path contains a '//' redirect pattern, sometimes used to disguise the real target.",
        "No suspicious '//' redirect pattern was found in the path.",
    ),
}

FEATURE_EXPLAIN_CONTINUOUS = {
    "suspicious_word_count": "The URL contains {v:.0f} word(s) commonly used in phishing (login, verify, secure, account...).",
    "num_hyphens": "The URL contains {v:.0f} hyphen(s) — an unusually high count can mimic a brand name.",
    "hyphen_in_host": "The hostname itself contains {v:.0f} hyphen(s), often used to mimic a brand (e.g. paypal-secure-login).",
    "entropy": "The URL has a randomness (entropy) score of {v:.2f}; high values are typical of auto-generated phishing links.",
    "url_length": "The URL is {v:.0f} characters long; unusually long URLs are often used to obscure the real destination.",
    "subdomain_count": "The URL uses {v:.0f} subdomain(s); an unusually high number is a common phishing pattern.",
    "digit_ratio": "{v:.0%} of the URL's characters are digits, which is unusually high for a legitimate link.",
    "tld_length": "The top-level domain is {v:.0f} characters long, which is unusual.",
    "path_length": "The URL path is {v:.0f} characters long.",
    "host_length": "The hostname is {v:.0f} characters long.",
    "num_dots": "The URL contains {v:.0f} dot(s).",
    "num_digits": "The URL contains {v:.0f} digit(s).",
    "num_slashes": "The URL contains {v:.0f} path segment separator(s) ('/').",
    "query_length": "The query string is {v:.0f} characters long.",
    "path_depth": "The URL path has a depth of {v:.0f} segment(s).",
    "num_query_params": "The URL has {v:.0f} query parameter(s).",
    "num_at": "The URL contains {v:.0f} '@' character(s), which can be used to disguise the real destination.",
    "num_equal": "The URL contains {v:.0f} '=' character(s).",
    "num_question": "The URL contains {v:.0f} '?' character(s).",
    "num_ampersand": "The URL contains {v:.0f} '&' character(s).",
    "num_percent": "The URL contains {v:.0f} '%' character(s), sometimes used for character encoding tricks.",
    "special_char_count": "The URL contains {v:.0f} special character(s) in total.",
    "num_letters": "The URL contains {v:.0f} letter character(s).",
}


def _explain_feature(name: str, value: float, impact: float = 0.0) -> str:
    # Binary templates already encode direction via the value itself
    # (true_text vs false_text), so no extra suffix is needed for those.
    if name in FEATURE_EXPLAIN_BINARY:
        true_text, false_text = FEATURE_EXPLAIN_BINARY[name]
        return true_text if value else false_text

    base = None
    if name in FEATURE_EXPLAIN_CONTINUOUS:
        try:
            base = FEATURE_EXPLAIN_CONTINUOUS[name].format(v=value)
        except (ValueError, KeyError):
            base = None
    if base is None:
        base = f"'{name}' contributed to this verdict (value={value})."

    # Continuous features can push toward either verdict depending on this
    # URL's actual value, so make the direction explicit from the SHAP sign
    # rather than assuming the static template always means "risky".
    if impact > 0.01:
        return base + " This pushes the verdict toward malicious/suspicious."
    elif impact < -0.01:
        return base + " This pushes the verdict toward safe."
    return base


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class URLCheckRequest(BaseModel):
    url: str = Field(..., min_length=3, max_length=2048)


class FeatureContribution(BaseModel):
    feature: str
    value: float
    impact: float
    explanation: str


class URLCheckResponse(BaseModel):
    url: str
    verdict: str
    malicious_probability: float
    confidence: float
    top_features: list[FeatureContribution]
    from_cache: bool
    model_used: str
    scanned_at: str


# ---------------------------------------------------------------------------
# Core classification logic
# ---------------------------------------------------------------------------
def _verdict_from_probability(p_malicious: float) -> str:
    if p_malicious >= 0.85:
        return "malicious"
    if p_malicious >= 0.35:
        return "suspicious"
    return "safe"


def _top_contributions(feat_dict: dict, X_row: np.ndarray, n: int = 5):
    """Rank the URL's own features by contribution to the malicious verdict."""
    contributions = []

    if SHAP_AVAILABLE:
        try:
            raw_shap = explainer.shap_values(X_row)
            arr = np.array(raw_shap)
            # Normalize across the shapes different SHAP/model combos return:
            #   (n_samples, n_features)             -> single-output model (e.g. XGBoost binary)
            #   (n_samples, n_features, n_classes)   -> per-class output (e.g. RandomForest)
            #   (n_classes, n_samples, n_features)   -> older SHAP API
            if arr.ndim == 2:
                sv = arr[0]
            elif arr.ndim == 3 and arr.shape[-1] in (1, 2):
                # (n_samples, n_features, n_classes) -> take the "malicious" class (last)
                sv = arr[0, :, -1]
            elif arr.ndim == 3:
                # (n_classes, n_samples, n_features) -> take the "malicious" class (last)
                sv = arr[-1][0]
            else:
                sv = np.ravel(arr)[: len(FEATURE_NAMES)]

            row_values = X_row.values[0] if hasattr(X_row, "values") else X_row[0]
            for name, val, impact in zip(FEATURE_NAMES, row_values, sv):
                contributions.append((name, float(val), float(impact)))
            contributions.sort(key=lambda t: -abs(t[2]))
        except Exception:
            contributions = []

    if not contributions:
        # fallback: global importance x whether this URL's value is "elevated"
        for name, imp in GLOBAL_IMPORTANCE:
            val = feat_dict.get(name, 0)
            contributions.append((name, float(val), float(imp) * (1 if val else 0.3)))
        contributions.sort(key=lambda t: -t[2])

    results = []
    for name, val, impact in contributions[:n]:
        explanation = _explain_feature(name, val, impact)
        results.append(
            FeatureContribution(feature=name, value=round(val, 3),
                                 impact=round(impact, 4), explanation=explanation)
        )
    return results


def _classify(url: str):
    feats = extract_features(url)
    X_row = pd.DataFrame([[feats[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)

    proba = model.predict_proba(X_row)[0]
    p_malicious = float(proba[1])
    verdict = _verdict_from_probability(p_malicious)
    confidence = round((p_malicious if verdict != "safe" else 1 - p_malicious) * 100, 1)

    top_feats = _top_contributions(feats, X_row, n=5)

    return {
        "verdict": verdict,
        "malicious_probability": round(p_malicious * 100, 1),
        "confidence": confidence,
        "top_features": [f.model_dump() for f in top_feats],
    }


def _url_hash(url: str) -> str:
    return hashlib.sha256(url.strip().lower().encode()).hexdigest()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": SELECTED_MODEL_NAME,
        "model_metrics": MODEL_METRICS["comparison"][SELECTED_MODEL_NAME],
        "shap_explainability": SHAP_AVAILABLE,
    }


@app.post("/api/check-url", response_model=URLCheckResponse)
def check_url(req: URLCheckRequest, db: Session = Depends(get_session)):
    url = req.url.strip()
    if not url:
        raise HTTPException(400, "URL must not be empty")

    key = _url_hash(url)
    now = time.time()

    cached = _CACHE.get(key)
    if cached and cached[1] > now:
        result = cached[0]
        from_cache = True
    else:
        result = _classify(url)
        _CACHE[key] = (result, now + CACHE_TTL_SECONDS)
        from_cache = False

    record = ScanRecord(
        url=url,
        verdict=result["verdict"],
        confidence=result["confidence"],
        malicious_probability=result["malicious_probability"],
        top_features=json.dumps(result["top_features"]),
        from_cache=1 if from_cache else 0,
    )
    db.add(record)
    db.commit()

    return URLCheckResponse(
        url=url,
        verdict=result["verdict"],
        malicious_probability=result["malicious_probability"],
        confidence=result["confidence"],
        top_features=result["top_features"],
        from_cache=from_cache,
        model_used=SELECTED_MODEL_NAME,
        scanned_at=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/api/history")
def history(limit: int = 25, db: Session = Depends(get_session)):
    rows = (
        db.query(ScanRecord)
        .order_by(desc(ScanRecord.created_at))
        .limit(min(limit, 100))
        .all()
    )
    return [
        {
            "id": r.id,
            "url": r.url,
            "verdict": r.verdict,
            "confidence": r.confidence,
            "malicious_probability": r.malicious_probability,
            "from_cache": bool(r.from_cache),
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/api/stats")
def stats(db: Session = Depends(get_session)):
    total = db.query(func.count(ScanRecord.id)).scalar() or 0
    by_verdict = dict(
        db.query(ScanRecord.verdict, func.count(ScanRecord.id))
        .group_by(ScanRecord.verdict)
        .all()
    )
    cached_count = (
        db.query(func.count(ScanRecord.id)).filter(ScanRecord.from_cache == 1).scalar() or 0
    )

    since = datetime.now(timezone.utc) - timedelta(days=7)
    daily_rows = (
        db.query(
            func.date(ScanRecord.created_at).label("day"),
            ScanRecord.verdict,
            func.count(ScanRecord.id),
        )
        .filter(ScanRecord.created_at >= since)
        .group_by("day", ScanRecord.verdict)
        .all()
    )
    trend = {}
    for day, verdict, count in daily_rows:
        trend.setdefault(day, {"safe": 0, "suspicious": 0, "malicious": 0})
        trend[day][verdict] = count

    return {
        "total_scans": total,
        "by_verdict": {
            "safe": by_verdict.get("safe", 0),
            "suspicious": by_verdict.get("suspicious", 0),
            "malicious": by_verdict.get("malicious", 0),
        },
        "cache_hit_rate": round((cached_count / total) * 100, 1) if total else 0,
        "trend": trend,
        "top_risk_features": GLOBAL_IMPORTANCE[:8],
        "model_metrics": MODEL_METRICS["comparison"],
        "selected_model": SELECTED_MODEL_NAME,
    }


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------
app.mount("/static", StaticFiles(directory=FRONTEND_DIR / "static"), name="static")


@app.get("/")
def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")
