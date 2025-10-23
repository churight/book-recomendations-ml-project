import faiss
import numpy as np
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import pandas as pd
import joblib

class CollaborativeFilteringSystem:
    def __init__(self, n_svd_components=100):
        self.user_embeddings = None
        self.item_embeddings = None
        self.faiss_index = None
        self.interactions_df = None
        self.n_svd_components = n_svd_components
        self.user_id_to_code = None
        self.item_id_to_code = None
        self.code_to_item_id = None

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

    def recommend(self, user_id, num_recommendations=10):
        """Generate recommendations based on user-item similarity"""
        user_code = self.user_id_to_code[user_id]
        user_embedding = self.user_embeddings[user_code]

        # Get top-k similar items using FAISS
        candidate_items, similarities = self.get_candidate_items(user_embedding, k=num_recommendations * 5)  # Oversample to rank
        recommended_items = [self.code_to_item_id[code] for code in candidate_items[:num_recommendations]]

        return recommended_items, similarities[:num_recommendations]

    def get_candidate_items(self, user_embedding, k=100):
        """Get top-k similar items using FAISS"""
        user_emb = user_embedding.reshape(1, -1).astype("float32")
        similarities, item_indices = self.faiss_index.search(user_emb, k)
        return item_indices[0], similarities[0]

    def save(self, path="cf_model"):
        """Save model + embeddings"""
        np.save(f"{path}_user_embeddings.npy", self.user_embeddings)
        np.save(f"{path}_item_embeddings.npy", self.item_embeddings)
        joblib.dump(self.user_id_to_code, f"{path}_user_id_to_code.pkl")
        joblib.dump(self.item_id_to_code, f"{path}_item_id_to_code.pkl")
        joblib.dump(self.code_to_item_id, f"{path}_code_to_item_id.pkl")
        joblib.dump(self.interactions_df, f"{path}_interactions_df.pkl")
        print("Model saved ✅")

    def load(self, path="cf_model"):
        """Load model + embeddings"""
        self.user_embeddings = np.load(f"{path}_user_embeddings.npy")
        self.item_embeddings = np.load(f"{path}_item_embeddings.npy")
        self.user_id_to_code = joblib.load(f"{path}_user_id_to_code.pkl")
        self.item_id_to_code = joblib.load(f"{path}_item_id_to_code.pkl")
        self.code_to_item_id = joblib.load(f"{path}_code_to_item_id.pkl")
        self.interactions_df = joblib.load(f"{path}_interactions_df.pkl")

        # Rebuild FAISS index
        dim = self.item_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.item_embeddings.astype("float32"))
        print("Model loaded ✅")