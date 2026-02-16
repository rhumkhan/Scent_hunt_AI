import sys
import os
import logging

# Configure logging to show only errors to keep output clean for user
logging.basicConfig(level=logging.ERROR)

def main():
    print("⏳ Initializing ScentHunt AI... (this may take a moment)")
    
    # Add project root to path to import fragrance_model
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    try:
        from fragrance_model import HybridRecommender
    except ImportError:
        print("❌ Error: Could not import 'fragrance_model'. Make sure you are in the project root directory.")
        return

    # Initialize recommender
    recommender = HybridRecommender()
    
    # Paths to data files
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "processed_data", "perfume_data.pkl")
    embeddings_path = os.path.join(base_dir, "data", "processed_data", "perfume_embeddings.pkl")
    tfidf_path = os.path.join(base_dir, "data", "processed_data", "tfidf_features.pkl")
    notes_embeddings_path = os.path.join(base_dir, "data", "processed_data", "notes_embeddings.pkl")

    # Check if files exist
    missing_files = []
    for path in [data_path, embeddings_path, tfidf_path]:
        if not os.path.exists(path):
            missing_files.append(path)
    
    if missing_files:
        print("❌ Error: Missing required data files:")
        for f in missing_files:
            print(f"   - {f}")
        print("\nPlease ensure you have run the data processing pipeline first.")
        return

    # Load data
    try:
        success = recommender.load_data(data_path, embeddings_path, tfidf_path, notes_embeddings_path)
        if not success:
            print("❌ Failed to load fragrance data.")
            return
    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        return

    print("\n✅ ScentHunt AI Ready!")
    print("="*60)
    print("Usage: Type your perfume preference (e.g., 'fresh citrus for summer').")
    print("Type 'exit' or 'quit' to close the program.")
    print("="*60)

    while True:
        try:
            query = input("\n🔎 Enter your request: ").strip()
            
            if query.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye! Happy scent hunting!")
                break
            
            if not query:
                continue
                
            print(f"   Searching for '{query}'...")
            
            # Perform hybrid search
            # We'll extract some simple implicit filters based on keywords
            filters = {}
            query_lower = query.lower()
            if 'men' in query_lower or 'male' in query_lower:
                filters['gender'] = 'male'
            elif 'women' in query_lower or 'female' in query_lower:
                filters['gender'] = 'female'

            results = recommender.hybrid_search(query, k=5, filters=filters)
            
            if not results:
                print("   ❌ No matching perfumes found. Try a different query.")
            else:
                print(f"\n✨ Top 5 Recommendations:")
                for i, res in enumerate(results):
                    print("-" * 60)
                    print(f"#{i+1}: {res['name']} ({res['brand']})")
                    print(f"    Match: {res['similarity']*100:.1f}%")
                    print(f"    Notes: {', '.join(res['notes'][:5])}...")
                    
                    # Display some key tags if available
                    tags = res.get('tags', {})
                    descriptors = []
                    if tags.get('freshness', 0) > 0.6: descriptors.append("Fresh")
                    if tags.get('sweetness', 0) > 0.6: descriptors.append("Sweet")
                    if tags.get('spiciness', 0) > 0.6: descriptors.append("Spicy")
                    if tags.get('longevity_score', 0) > 0.7: descriptors.append("Long-lasting")
                    
                    if descriptors:
                        print(f"    Profile: {', '.join(descriptors)}")

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ An error occurred: {str(e)}")

if __name__ == "__main__":
    main()
