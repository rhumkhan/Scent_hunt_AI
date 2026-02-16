import sys
import os

sys.path.append('e:/p1')
from fragrance_model import HybridRecommender

# Paths
DATA_PATH = "e:/p1/data/processed_data/perfume_data.pkl"
EMBEDDINGS_PATH = "e:/p1/data/processed_data/perfume_embeddings.pkl"
NOTES_EMBEDDINGS_PATH = "e:/p1/data/processed_data/notes_embeddings.pkl"
TFIDF_PATH = "e:/p1/data/processed_data/tfidf_features.pkl"

def test_search_queries():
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
        print("✅ Notes FAISS index loaded - search will prioritize SCENT PROFILE!\n")
    else:
        print("⚠️ Notes FAISS index NOT loaded - using default embeddings.\n")

    # Test queries that should return scent-based matches
    test_queries = [
        "floral perfume",
        "fresh citrus",
        "woody and spicy",
        "sweet vanilla"
    ]
    
    for query in test_queries:
        print("=" * 60)
        print(f"Query: '{query}'")
        print("=" * 60)
        
        results = recommender.search_by_embedding(query, k=3)
        
        if not results:
            print("❌ No results found!\n")
            continue
            
        for i, res in enumerate(results):
            print(f"\n{i+1}. {res['name']} - {res['brand']}")
            print(f"   Similarity: {res['similarity']:.4f}")
            print(f"   Notes: {', '.join(res['notes'])}")
            
            # Show key scent tags
            tags = res.get('tags', {})
            scent_tags = {k: v for k, v in tags.items() if k in 
                         ['floral', 'citrus', 'woody', 'sweetness', 'spiciness', 'freshness'] and v > 0.5}
            if scent_tags:
                print(f"   Key Scent Tags: {scent_tags}")
        
        print("\n")

if __name__ == "__main__":
    test_search_queries()
