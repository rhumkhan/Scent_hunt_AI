import sys
sys.path.append('e:/p1')
from fragrance_model import HybridRecommender

DATA_PATH = "e:/p1/data/processed_data/perfume_data.pkl"
EMBEDDINGS_PATH = "e:/p1/data/processed_data/perfume_embeddings.pkl"
NOTES_EMBEDDINGS_PATH = "e:/p1/data/processed_data/notes_embeddings.pkl"
TFIDF_PATH = "e:/p1/data/processed_data/tfidf_features.pkl"

def test_context_queries():
    print("🚀 Initializing Recommender...")
    recommender = HybridRecommender()
    
    print("📥 Loading Data...")
    success = recommender.load_data(
        DATA_PATH, EMBEDDINGS_PATH, TFIDF_PATH, NOTES_EMBEDDINGS_PATH
    )
    
    if not success:
        print("❌ Failed to load data")
        return

    print("✅ Data loaded\n")

    # Test both scent-based AND context-based queries
    test_queries = [
        ("floral perfume", "SCENT"),
        ("fresh citrus", "SCENT"),
        ("summer fragrance", "CONTEXT"),
        ("office perfume", "CONTEXT"),
        ("date night scent", "CONTEXT"),
        ("winter cologne", "CONTEXT")
    ]
    
    for query, query_type in test_queries:
        print("=" * 60)
        print(f"Query: '{query}' [{query_type}]")
        print("=" * 60)
        
        results = recommender.search_by_embedding(query, k=3)
        
        if not results:
            print("❌ No results!\n")
            continue
            
        for i, res in enumerate(results):
            print(f"\n{i+1}. {res['name']} - {res['brand']}")
            print(f"   Similarity: {res['similarity']:.4f}")
            print(f"   Notes: {', '.join(res['notes'][:3])}...")
        
        print("\n")

if __name__ == "__main__":
    test_context_queries()
