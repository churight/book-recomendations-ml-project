# file: train.py
import pandas as pd
from model import HybridRecommendationSystem

# Load dataset
interactions_df = pd.read_csv("data/full.csv")
interactions_df = interactions_df.rename(columns={"user-id": "user_id", "isbn": "item_id"})
interactions_df = interactions_df[["user_id", "item_id", "rating"]]

# Initialize recommender
recsys = HybridRecommendationSystem(n_svd_components=100)

# Build embeddings
print("Building embeddings...")
recsys.build_embeddings(interactions_df)

# Train LightGBM ranker
print("Training ranker...")
recsys.train_ranker(interactions_df)

# Save model
print("Saving model...")
recsys.save("recsys_data/recsys_model")
print("Done ✅")