import joblib
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Literal

app = FastAPI(title="Course Recommendation API", version="1.0.0")

# Load pre-trained recommender at startup
MODEL_PATH = "models/recommender_model.joblib"
rec = joblib.load(MODEL_PATH)


class RecommendationResponse(BaseModel):
    user_id: int
    model: str
    is_cold_start: bool
    recommended_courses: List[str]


@app.get("/")
def health_check():
    return {"status": "healthy", "total_courses": len(rec.all_courses)}


@app.get("/recommend", response_model=RecommendationResponse)
def get_recommendations(
    user_id: int = Query(..., description="Target User ID (use -1 for new cold-start user)"),
    model: Literal["hybrid", "svd", "content", "user_cf", "item_cf", "popularity"] = Query("hybrid"),
    top_n: int = Query(5, ge=1, le=20),
    alpha: float = Query(0.6, ge=0.0, le=1.0, description="SVD weight for hybrid model")
):
    is_cold_start = (
        rec.user_item_train is None
        or user_id not in rec.user_item_train.index
        or (rec.user_item_train.loc[user_id] > 0).sum() == 0
    )

    if model == "popularity" or is_cold_start:
        courses = rec.recommend_popularity(top_n=top_n)["course_name"].tolist()
    elif model == "hybrid":
        courses = rec.hybrid_recommender(user_id=user_id, top_n=top_n, alpha=alpha)
    elif model == "svd":
        courses = rec.recommend_svd(user_id=user_id, top_n=top_n)
    elif model == "content":
        courses = rec.recommend_content_based(user_id=user_id, top_n=top_n)
    elif model == "user_cf":
        courses = rec.recommend_user_cf(user_id=user_id, top_n=top_n)
    elif model == "item_cf":
        courses = rec.recommend_item_cf(user_id=user_id, top_n=top_n)
    else:
        raise HTTPException(status_code=400, detail="Invalid model type")

    return RecommendationResponse(
        user_id=user_id,
        model="popularity (cold-start fallback)" if is_cold_start and model != "popularity" else model,
        is_cold_start=is_cold_start,
        recommended_courses=courses
    )