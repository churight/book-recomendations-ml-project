from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import pandas as pd
from model import HybridRecommendationSystem 
from faiss_model import CollaborativeFilteringSystem  # CF model
from svg_model import ContentBasedRankingSystem  # CB ranking model 

app = FastAPI(title="Hybrid Recommender API")

recsys_hybrid = HybridRecommendationSystem()
recsys_hybrid.load("./recsys_data/recsys_model")  

recsys_faiss = CollaborativeFilteringSystem()
recsys_faiss.load("./recsys_data/cf_model")  

recsys_svg = ContentBasedRankingSystem()
recsys_svg.load("./recsys_data/cb_ranking_model")  

interactions_df = pd.read_csv("data/full.csv")
title_mapping = interactions_df.set_index("isbn")["title"].to_dict()

class RecommendationRequest(BaseModel):
    user_id: str
    num_recommendations: int = 10

class RecommendationResponse(BaseModel):
    recommended_items: list[str]
    scores: list[float]

@app.get("/")
def root():
    return {"message": "Hybrid Recommender API is running!"}

@app.post("/recommend/hybrid/", response_model=RecommendationResponse)
def recommend(req: RecommendationRequest):
    try:
        user_id = int(req.user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid user_id format; must be an integer")

    if user_id not in recsys_hybrid.user_id_to_code:
        raise HTTPException(status_code=404, detail="User not found")

    items, scores = recsys_hybrid.recommend(user_id, req.num_recommendations)
    titles = [title_mapping.get(item, "Unknown Title") for item in items]
    return RecommendationResponse(
        recommended_items=titles,
        scores=scores.tolist()
    )

@app.post("/recommend/faiss/", response_model=RecommendationResponse)
def recommend(req: RecommendationRequest):
    try:
        user_id = int(req.user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid user_id format; must be an integer")

    if user_id not in recsys_faiss.user_id_to_code:
        raise HTTPException(status_code=404, detail="User not found")

    items, scores = recsys_faiss.recommend(user_id, req.num_recommendations)
    titles = [title_mapping.get(item, "Unknown Title") for item in items]
    return RecommendationResponse(
        recommended_items=titles,
        scores=scores.tolist()
    )

@app.post("/recommend/svg/", response_model=RecommendationResponse)
def recommend(req: RecommendationRequest):
    try:
        user_id = int(req.user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid user_id format; must be an integer")

    # Check if user_id_to_code is valid
    if recsys_svg.user_id_to_code is None:
        raise HTTPException(status_code=500, detail="User ID mapping is not available. Please retrain the model.")
    if user_id not in recsys_svg.user_id_to_code:
        raise HTTPException(status_code=404, detail="User not found")

    items, scores = recsys_svg.recommend(user_id, req.num_recommendations)
    titles = [title_mapping.get(item, "Unknown Title") for item in items]
    return RecommendationResponse(
        recommended_items=titles,
        scores=scores.tolist()
    )
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)