from model import HybridRecommendationSystem
recsys = HybridRecommendationSystem()
recsys.load("./recsys_data/cb_ranking_model")
print(list(recsys.user_id_to_code.keys()))
print("Load successful!")