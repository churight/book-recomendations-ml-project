import numpy as np
from lightgbm import LGBMRanker
import pandas as pd
import joblib

class ContentBasedRankingSystem:
    def __init__(self, max_user_interactions=5000):
        self.interactions_df = None
        self.ranking_model = LGBMRanker(
            objective="lambdarank",
            n_estimators=100,
            learning_rate=0.05,
            random_state=42
        )
        self.user_id_to_code = None
        self.item_id_to_code = None
        self.code_to_item_id = None
        self.max_user_interactions = max_user_interactions

    def prepare_training_data(self, interactions_df):
        """Prepare data for ranking by capping user interactions"""
        df = interactions_df.copy()
        
        user_counts = df.groupby("user_id").size()
        power_users = user_counts[user_counts > self.max_user_interactions].index
        
        if len(power_users) > 0:
            print(f"Found {len(power_users)} users with >{self.max_user_interactions} interactions")
            print(f"Sampling {self.max_user_interactions} interactions per power user...")
            
            normal_users_df = df[~df["user_id"].isin(power_users)]
            power_users_df = df[df["user_id"].isin(power_users)]
            
            sampled_power_users = power_users_df.groupby("user_id").sample(
                n=self.max_user_interactions, 
                random_state=42
            )
            
            df = pd.concat([normal_users_df, sampled_power_users], ignore_index=True)
            print(f"Training data reduced from {len(interactions_df)} to {len(df)} rows")
        
        return df

    def build_ranking_features_vectorized(self, interactions_df=None, batch_size=50000):
        """Vectorized construction of ranking features with batching"""
        df = interactions_df if interactions_df is not None else self.interactions_df
        
        df = self.prepare_training_data(df)

        # Generate mappings
        self.user_id_to_code = {uid: idx for idx, uid in enumerate(df["user_id"].unique())}
        self.item_id_to_code = {iid: idx for idx, iid in enumerate(df["item_id"].unique())}
        self.code_to_item_id = {v: k for k, v in self.item_id_to_code.items()}

        print("Computing item statistics...")
        item_stats = df.groupby("item_id").agg(
            item_popularity=("rating", "count"),
            item_avg_rating=("rating", "mean")
        )
        print("Computing user statistics...")
        user_stats = df.groupby("user_id").agg(
            user_interactions=("rating", "count"),
            user_avg_rating=("rating", "mean")
        )

        X_list, y_list, group_list = [], [], []
        
        n_batches = (len(df) + batch_size - 1) // batch_size
        print(f"Processing {len(df)} rows in {n_batches} batches...")
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(df))
            df_batch = df.iloc[start_idx:end_idx].copy()
            
            if (batch_idx + 1) % 5 == 0:
                print(f"  Batch {batch_idx + 1}/{n_batches}...")
            
            df_batch = df_batch.join(item_stats, on="item_id").join(user_stats, on="user_id")

            X_batch = np.vstack([
                df_batch["item_popularity"].values,
                df_batch["user_interactions"].values,
                df_batch["user_avg_rating"].values,
                df_batch["item_avg_rating"].values
            ]).T.astype(np.float32)

            y_batch = df_batch["rating"].values
            group_batch = df_batch.groupby("user_id").size().values

            X_list.append(X_batch)
            y_list.append(y_batch)
            group_list.append(group_batch)
        
        print("Concatenating batches...")
        X = np.vstack(X_list)
        y = np.concatenate(y_list)
        group = np.concatenate(group_list)
        
        return X, y, group

    def train_ranker(self, interactions_df=None, batch_size=50000):
        """Train LightGBM Ranker"""
        X, y, group = self.build_ranking_features_vectorized(interactions_df, batch_size)
        print(f"Training LightGBM ranker on {len(X)} samples with {len(group)} groups...")
        print(f"Max group size: {group.max()}, Min group size: {group.min()}")
        self.ranking_model.fit(X, y, group=group)
        print("Training complete!")

    def recommend(self, user_id, num_recommendations=10, k=100):
        """Generate ranked recommendations based on precomputed stats"""
        df = self.interactions_df
        # Get user-specific items
        user_items = df[df["user_id"] == user_id]["item_id"].drop_duplicates().tolist()
        
        # If user has fewer items than num_recommendations, supplement with popular items
        if len(user_items) < num_recommendations:
            popular_items = df.groupby("item_id")["rating"].count().sort_values(ascending=False).head(
                num_recommendations - len(user_items)
            ).index.tolist()
            candidate_items = list(set(user_items + popular_items))[:k]
        else:
            candidate_items = user_items[:k]

        # Get precomputed stats
        item_stats = df.groupby("item_id").agg(
            item_popularity=("rating", "count"),
            item_avg_rating=("rating", "mean")
        )
        user_stats = df.groupby("user_id").agg(
            user_interactions=("rating", "count"),
            user_avg_rating=("rating", "mean")
        ).loc[user_id]

        item_popularity = item_stats.reindex(candidate_items, fill_value=0)["item_popularity"].values
        item_avg_rating = item_stats.reindex(candidate_items, fill_value=0)["item_avg_rating"].values
        user_interactions = user_stats["user_interactions"]
        user_avg_rating = user_stats["user_avg_rating"]

        X = np.vstack([
            item_popularity,
            np.full(len(candidate_items), user_interactions),
            np.full(len(candidate_items), user_avg_rating),
            item_avg_rating
        ]).T.astype(np.float32)

        ranking_scores = self.ranking_model.predict(X)
        top_indices = np.argsort(ranking_scores)[-num_recommendations:][::-1]
        
        # Ensure exactly num_recommendations items are returned
        recommended_items = [candidate_items[i] for i in top_indices[:num_recommendations] if i < len(candidate_items)]
        if len(recommended_items) < num_recommendations:
            # Pad with the highest-scored remaining items
            remaining_indices = [i for i in range(len(candidate_items)) if i not in top_indices[:num_recommendations]]
            remaining_items = [candidate_items[i] for i in remaining_indices]
            recommended_items.extend(remaining_items[:num_recommendations - len(recommended_items)])

        return recommended_items[:num_recommendations], ranking_scores[top_indices[:num_recommendations]]

    def save(self, path="cb_ranking_model"):
        """Save model + data"""
        joblib.dump(self.ranking_model, f"{path}_ranker.pkl")
        joblib.dump(self.user_id_to_code, f"{path}_user_id_to_code.pkl")
        joblib.dump(self.item_id_to_code, f"{path}_item_id_to_code.pkl")
        joblib.dump(self.code_to_item_id, f"{path}_code_to_item_id.pkl")
        joblib.dump(self.interactions_df, f"{path}_interactions_df.pkl")
        print("Model saved ✅")

    def load(self, path="cb_ranking_model"):
        """Load model + data"""
        self.ranking_model = joblib.load(f"{path}_ranker.pkl")
        self.user_id_to_code = joblib.load(f"{path}_user_id_to_code.pkl")
        self.item_id_to_code = joblib.load(f"{path}_item_id_to_code.pkl")
        self.code_to_item_id = joblib.load(f"{path}_code_to_item_id.pkl")
        self.interactions_df = joblib.load(f"{path}_interactions_df.pkl")
        print("Model loaded ✅")