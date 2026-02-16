import sys
import os
import logging
from pprint import pprint

# Add current directory to path
sys.path.append('e:/p1')

from fragrance_model import HybridRecommender

# Paths
DATA_PATH = "e:/p1/data/processed_data/perfume_data.pkl"
EMBEDDINGS_PATH = "e:/p1/data/processed_data/perfume_embeddings.pkl"
NOTES_EMBEDDINGS_PATH = "e:/p1/data/processed_data/notes_embeddings.pkl"
TFIDF_PATH = "e:/p1/data/processed_data/tfidf_features.pkl"

def test_similarity():
    print("🚀 Initializing Recommender...")
    recommender = HybridRecommender()
    
    print("📥 Loading Data...")
    success = recommender.load_data(
        DATA_PATH,
        EMBEDDINGS_PATH,
        TFIDF_PATH,
        NOTES_EMBEDDINGS_PATH
    )
    
    if not success:
        print("❌ Failed to load data")
        return

    # Check if notes index was built
    if hasattr(recommender, 'notes_faiss_index') and recommender.notes_faiss_index is not None:
        print("✅ Notes FAISS index loaded successfully!")
    else:
        print("❌ Notes FAISS index NOT loaded.")
        return

    # Test with the first perfume available in the notes embeddings
    test_id = list(recommender.notes_embeddings.keys())[0]
    
    perfume = recommender.perfume_data[recommender.id_to_index[test_id]]
    print(f"\n🔎 Finding similar perfumes for: {perfume['name']} ({perfume['brand']})")
    print(f"   Notes: {', '.join(perfume['notes'][:5])}...")

    results = recommender.find_similar(test_id, k=5)
    
    print("\n📊 Results (Notes-Based Similarity):")
    for i, res in enumerate(results):
        print(f"{i+1}. {res['name']} ({res['brand']}) - Score: {res['similarity']:.4f}")
        print(f"   Notes: {', '.join(res['notes'])}")
        print("-" * 40)

if __name__ == "__main__":
    test_similarity()
