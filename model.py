import faiss
import numpy as np
from lightgbm import LGBMRanker
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import pandas as pd
import joblib

class HybridRecommendationSystem:
    def __init__(self, n_svd_components=100, max_user_interactions=5000):
        self.user_embeddings = None
        self.item_embeddings = None
        self.faiss_index = None
        self.interactions_df = None
        self.n_svd_components = n_svd_components
        self.max_user_interactions = max_user_interactions
        self.user_id_to_code = None
        self.item_id_to_code = None
        self.code_to_item_id = None

        self.ranking_model = LGBMRanker(
            objective="lambdarank",
            n_estimators=100,
            learning_rate=0.05,
            random_state=42
        )

    def build_embeddings(self, interactions_df):
        """Build embeddings using TruncatedSVD (matrix factorization)"""
        self.interactions_df = interactions_df.copy()

        # Map user/item to codes
        self.user_codes = interactions_df["user_id"].astype("category").cat.codes
        self.item_codes = interactions_df["item_id"].astype("category").cat.codes
        ratings = interactions_df["rating"].astype(float)

        n_users = self.user_codes.nunique()
        n_items = self.item_codes.nunique()

        sparse_matrix = csr_matrix(
            (ratings, (self.user_codes, self.item_codes)),
            shape=(n_users, n_items)
        )

        svd = TruncatedSVD(n_components=self.n_svd_components, random_state=42)
        self.user_embeddings = svd.fit_transform(sparse_matrix)
        self.item_embeddings = svd.components_.T

        # FAISS index for approximate nearest neighbor search
        dim = self.item_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)  # inner product similarity
        self.faiss_index.add(self.item_embeddings.astype("float32"))

        # Save mapping dicts
        self.user_id_to_code = dict(zip(interactions_df["user_id"], self.user_codes))
        self.item_id_to_code = dict(zip(interactions_df["item_id"], self.item_codes))
        self.code_to_item_id = {v: k for k, v in self.item_id_to_code.items()}

    def get_candidate_items(self, user_embedding, k=100):
        """Get top-k similar items using FAISS"""
        user_emb = user_embedding.reshape(1, -1).astype("float32")
        similarities, item_indices = self.faiss_index.search(user_emb, k)
        return item_indices[0], similarities[0]

    def prepare_training_data(self, interactions_df):
        """Prepare data for ranking by capping user interactions"""
        df = interactions_df.copy()
        
        # Count interactions per user
        user_counts = df.groupby("user_id").size()
        power_users = user_counts[user_counts > self.max_user_interactions].index
        
        if len(power_users) > 0:
            print(f"Found {len(power_users)} users with >{self.max_user_interactions} interactions")
            print(f"Sampling {self.max_user_interactions} interactions per power user...")
            
            # Sample from power users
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
        
        # Prepare training data (cap user interactions)
        df = self.prepare_training_data(df)

        # Precompute aggregates once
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

        # Process in batches to avoid memory issues
        X_list = []
        y_list = []
        group_list = []
        
        n_batches = (len(df) + batch_size - 1) // batch_size
        print(f"Processing {len(df)} rows in {n_batches} batches...")
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(df))
            df_batch = df.iloc[start_idx:end_idx].copy()
            
            if (batch_idx + 1) % 5 == 0:
                print(f"  Batch {batch_idx + 1}/{n_batches}...")
            
            # Join stats
            df_batch = df_batch.join(item_stats, on="item_id").join(user_stats, on="user_id")

            # Compute similarity between user/item embeddings
            user_codes = df_batch["user_id"].map(self.user_id_to_code).values
            item_codes = df_batch["item_id"].map(self.item_id_to_code).values

            user_embs = self.user_embeddings[user_codes]
            item_embs = self.item_embeddings[item_codes]
            similarities = np.sum(user_embs * item_embs, axis=1)

            # Construct feature matrix
            X_batch = np.vstack([
                df_batch["item_popularity"].values,
                df_batch["user_interactions"].values,
                df_batch["user_avg_rating"].values,
                df_batch["item_avg_rating"].values,
                similarities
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
        
        # Final safety check
        max_group_size = group.max()
        if max_group_size > 10000:
            print(f"WARNING: Max group size {max_group_size} still exceeds LightGBM limit!")

        return X, y, group

    def train_ranker(self, interactions_df=None, batch_size=50000):
        """Train LightGBM Ranker"""
        X, y, group = self.build_ranking_features_vectorized(interactions_df, batch_size)
        print(f"Training LightGBM ranker on {len(X)} samples with {len(group)} groups...")
        print(f"Max group size: {group.max()}, Min group size: {group.min()}")
        self.ranking_model.fit(X, y, group=group)
        print("Training complete!")

    def recommend(self, user_id, num_recommendations=10):
        """Generate ranked recommendations"""
        user_code = self.user_id_to_code[user_id]
        user_embedding = self.user_embeddings[user_code]

        candidate_items, _ = self.get_candidate_items(user_embedding, k=100)

        # Build ranking features
        user_embs = np.repeat(user_embedding.reshape(1, -1), len(candidate_items), axis=0)
        item_embs = self.item_embeddings[candidate_items]
        similarities = np.sum(user_embs * item_embs, axis=1)

        # Get precomputed stats
        df = self.interactions_df
        item_stats = df.groupby("item_id").agg(
            item_popularity=("rating", "count"),
            item_avg_rating=("rating", "mean")
        )
        user_stats = df.groupby("user_id").agg(
            user_interactions=("rating", "count"),
            user_avg_rating=("rating", "mean")
        )

        candidate_item_ids = [self.code_to_item_id[code] for code in candidate_items]
        item_popularity = item_stats.reindex(candidate_item_ids, fill_value=0)["item_popularity"].values
        item_avg_rating = item_stats.reindex(candidate_item_ids, fill_value=0)["item_avg_rating"].values
        user_interactions = user_stats.loc[user_id, "user_interactions"]
        user_avg_rating = user_stats.loc[user_id, "user_avg_rating"]

        X = np.vstack([
            item_popularity,
            np.full(len(candidate_items), user_interactions),
            np.full(len(candidate_items), user_avg_rating),
            item_avg_rating,
            similarities
        ]).T.astype(np.float32)

        ranking_scores = self.ranking_model.predict(X)
        top_indices = np.argsort(ranking_scores)[-num_recommendations:][::-1]
        recommended_items = [self.code_to_item_id[code] for code in candidate_items[top_indices]]

        return recommended_items, ranking_scores[top_indices]
    
    def save(self, path="recsys_model"):
        """Save model + embeddings"""
        np.save(f"{path}_user_embeddings.npy", self.user_embeddings)
        np.save(f"{path}_item_embeddings.npy", self.item_embeddings)
        joblib.dump(self.ranking_model, f"{path}_ranker.pkl")
        joblib.dump(self.user_id_to_code, f"{path}_user_id_to_code.pkl")
        joblib.dump(self.item_id_to_code, f"{path}_item_id_to_code.pkl")
        joblib.dump(self.code_to_item_id, f"{path}_code_to_item_id.pkl")
        joblib.dump(self.interactions_df, f"{path}_interactions_df.pkl")
        print("Model saved ✅")

    def load(self, path="recsys_model"):
        """Load model + embeddings"""
        self.user_embeddings = np.load(f"{path}_user_embeddings.npy")
        self.item_embeddings = np.load(f"{path}_item_embeddings.npy")
        self.ranking_model = joblib.load(f"{path}_ranker.pkl")
        self.user_id_to_code = joblib.load(f"{path}_user_id_to_code.pkl")
        self.item_id_to_code = joblib.load(f"{path}_item_id_to_code.pkl")
        self.code_to_item_id = joblib.load(f"{path}_code_to_item_id.pkl")
        self.interactions_df = joblib.load(f"{path}_interactions_df.pkl")

        # Rebuild FAISS index
        dim = self.item_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.item_embeddings.astype("float32"))
        print("Model loaded ✅")