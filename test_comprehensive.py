import sys
sys.path.append('e:/p1')
from fragrance_model import HybridRecommender

print("🧪 Comprehensive Test - Notes + Season + Occasion Queries\n")

recommender = HybridRecommender()
print("📥 Loading data...")
recommender.load_data(
    'e:/p1/data/processed_data/perfume_data.pkl',
    'e:/p1/data/processed_data/perfume_embeddings.pkl',
    'e:/p1/data/processed_data/tfidf_features.pkl',
    'e:/p1/data/processed_data/notes_embeddings.pkl'  # New file with season/occasion
)

# Test queries covering different scenarios
test_queries = [
    # Scent-based (should work with notes)
    ("fresh citrus", "SCENT"),
    ("floral perfume", "SCENT"),
    ("woody and spicy", "SCENT"),
    ("sweet vanilla gourmand", "SCENT"),
    
    # Season-based (NEW - should work with enhanced embeddings)
    ("summer fragrance", "SEASON"),
    ("winter cologne", "SEASON"),
    ("spring floral", "SEASON"),
    
    # Occasion-based (NEW - should work with enhanced embeddings)
    ("office perfume", "OCCASION"),
    ("date night scent", "OCCASION"),
    ("party fragrance", "OCCASION"),
    
    # Mixed queries
    ("fresh for summer", "MIXED"),
    ("warm spicy winter fragrance", "MIXED"),
    ("light office scent", "MIXED"),
]

print("="*70)
for query, category in test_queries:
    print(f"\n🔎 Query: '{query}' [{category}]")
    print("-"*70)
    
    results = recommender.search_by_embedding(query, k=3)
    
    if results:
        print(f"✅ Found {len(results)} results:")
        for i, res in enumerate(results):
            print(f"   {i+1}. {res['name']} - {res['brand']}")
            print(f"      Similarity: {res['similarity']:.4f}")
            
            # Show relevant metadata
            if category in ["SEASON", "MIXED"]:
                # Try to show season if available
                print(f"      Notes: {', '.join(res['notes'][:3])}")
    else:
        print("❌ NO RESULTS!")
    
    print()

print("="*70)
print("\n✅ Test Complete!")
print("\n📊 Summary:")
print("- Scent queries should return note-based matches")
print("- Season queries should return season-appropriate perfumes")  
print("- Occasion queries should return context-appropriate perfumes")
print("- All queries should avoid brand/name bias")
