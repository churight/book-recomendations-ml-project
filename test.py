from model import HybridRecommendationSystem
recsys = HybridRecommendationSystem()
recsys.load("./data/recsys_model")
print(list(recsys.user_id_to_code.keys()))
print("Load successful!")