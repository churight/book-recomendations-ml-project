# file: train_all.py
import pandas as pd
from model import HybridRecommendationSystem
from faiss_model import CollaborativeFilteringSystem
from svg_model import ContentBasedRankingSystem

# Load data
interactions_df = pd.read_csv("data/full.csv")
interactions_df = interactions_df.rename(columns={"user-id": "user_id", "isbn": "item_id"})
interactions_df = interactions_df[["user_id", "item_id", "rating"]]

# CF Model
cf_recsys = CollaborativeFilteringSystem()
cf_recsys.build_embeddings(interactions_df)
cf_recsys.save("recsys_data/cf_model")

# CB Ranking Model
cb_recsys = ContentBasedRankingSystem()
cb_recsys.interactions_df = interactions_df  # Set data manually
cb_recsys.train_ranker()
cb_recsys.save("recsys_data/cb_ranking_model")

print("All models trained and saved ✅")