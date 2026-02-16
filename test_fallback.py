import sys
sys.path.append('e:/p1')
from fragrance_model import HybridRecommender

print("🚀 Testing fallback logic...")

recommender = HybridRecommender()
print("📥 Loading data...")
recommender.load_data(
    'e:/p1/data/processed_data/perfume_data.pkl',
    'e:/p1/data/processed_data/perfume_embeddings.pkl',
    'e:/p1/data/processed_data/tfidf_features.pkl',
    'e:/p1/data/processed_data/notes_embeddings.pkl'
)

# Test queries that should trigger fallback
test_queries = [
    "fresh for summer",
    "something fresh", 
    "floral perfume"
]

for query in test_queries:
    print(f"\n{'='*60}")
    print(f"Query: '{query}'")
    print('='*60)
    
    results = recommender.search_by_embedding(query, k=3)
    
    if results:
        print(f"✅ Found {len(results)} results:")
        for i, res in enumerate(results[:3]):
            print(f"{i+1}. {res['name']} - {res['brand']}")
            print(f"   Similarity: {res['similarity']:.4f}")
    else:
        print("❌ No results!")

print("\n✅ Test complete!")
