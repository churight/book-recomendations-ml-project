# file: main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import pandas as pd
from model import HybridRecommendationSystem  # import your class

# Initialize FastAPI
app = FastAPI(title="Hybrid Recommender API")

# Load your trained model
recsys = HybridRecommendationSystem()
recsys.load("./recsys_data/recsys_model")  # path to your saved model

# Load interactions data for title mapping (using full.csv)
interactions_df = pd.read_csv("data/full.csv")
title_mapping = interactions_df.set_index("isbn")["title"].to_dict()

# Request schema
class RecommendationRequest(BaseModel):
    user_id: str
    num_recommendations: int = 10

# Response schema
class RecommendationResponse(BaseModel):
    recommended_items: list[str]
    scores: list[float]

@app.get("/")
def root():
    return {"message": "Hybrid Recommender API is running!"}

@app.post("/recommend/", response_model=RecommendationResponse)
def recommend(req: RecommendationRequest):
    try:
        user_id = int(req.user_id)  # Convert to int since user_ids in data are integers
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid user_id format; must be an integer")

    if user_id not in recsys.user_id_to_code:
        raise HTTPException(status_code=404, detail="User not found")

    items, scores = recsys.recommend(user_id, req.num_recommendations)
    titles = [title_mapping.get(item, "Unknown Title") for item in items]
    return RecommendationResponse(
        recommended_items=titles,
        scores=scores.tolist()
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)