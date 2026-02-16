import sys
sys.path.append('e:/p1')
from fragrance_model import HybridRecommender

print("🔍 Testing 'warm spicy winter fragrance' query...")

recommender = HybridRecommender()
print("📥 Loading data...")
recommender.load_data(
    'e:/p1/data/processed_data/perfume_data.pkl',
    'e:/p1/data/processed_data/perfume_embeddings.pkl',
    'e:/p1/data/processed_data/tfidf_features.pkl',
    'e:/p1/data/processed_data/notes_embeddings.pkl'
)

query = "warm spicy winter fragrance"

print(f"\n{'='*60}")
print(f"Testing query: '{query}'")
print('='*60)

# Test each method separately
print("\n1️⃣ Embedding search:")
emb_results = recommender.search_by_embedding(query, k=5)
print(f"   Results: {len(emb_results)}")
if emb_results:
    for i, r in enumerate(emb_results[:2]):
        print(f"   - {r['name']} ({r['similarity']:.4f})")

print("\n2️⃣ TF-IDF search:")
tfidf_results = recommender.search_by_tfidf(query, k=5)
print(f"   Results: {len(tfidf_results)}")
if tfidf_results:
    for i, r in enumerate(tfidf_results[:2]):
        print(f"   - {r['name']} ({r['similarity']:.4f})")

print("\n3️⃣ Hybrid search:")
hybrid_results = recommender.hybrid_search(query, k=5)
print(f"   Results: {len(hybrid_results)}")
if hybrid_results:
    for i, r in enumerate(hybrid_results[:2]):
        print(f"   - {r['name']} ({r['similarity']:.4f})")
else:
    print("   ❌ NO RESULTS FROM HYBRID!")

print("\n✅ Test complete!")
