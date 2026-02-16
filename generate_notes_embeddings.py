import pickle
import os
import json
from sentence_transformers import SentenceTransformer
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
DATA_DIR = "e:/p1/data/processed_data"
INPUT_PATH = os.path.join(DATA_DIR, "perfume_data.pkl")
OUTPUT_PATH = os.path.join(DATA_DIR, "notes_embeddings.pkl1")

def generate_notes_embeddings():
    logger.info("🚀 Starting generation of notes-based embeddings...")
    
    # 1. Load existing data
    if not os.path.exists(INPUT_PATH):
        logger.error(f"❌ Input file not found: {INPUT_PATH}")
        return
    
    logger.info(f"Loading data from {INPUT_PATH}...")
    with open(INPUT_PATH, 'rb') as f:
        data = pickle.load(f)
        
    perfume_data = data['perfume_data']
    logger.info(f"Loaded {len(perfume_data)} perfumes.")
    
    # 2. Initialize Model
    logger.info("Loading SentenceTransformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # 3. Prepare Text for Embeddings
    texts = []
    perfume_ids = []
    
    logger.info("Preparing embedding texts (Notes + Tags + Season + Occasion)...")
    for perfume in perfume_data:
        # constructing text FOCUSED on scent profile AND context
        # We explicitly EXCLUDE name and brand to avoid bias
        
        # Tags to include (scent characteristics)
        tags = perfume.get('custom_tags', {})
        important_tags = {
            k: v for k, v in tags.items() 
            if k in ['freshness', 'spiciness', 'sweetness', 'woody', 'floral', 
                     'citrus', 'aquatic', 'oriental', 'gourmand', 'warmness',
                     'projection_level', 'longevity_score'] and v > 0.4
        }
        
        tag_str = ", ".join([f"{k}" for k in important_tags.keys()])
        
        # Get metadata
        metadata = perfume.get('metadata', {})
        season_list = metadata.get('season', [])
        occasion_list = metadata.get('occasion', [])
        
        # Format seasons and occasions
        seasons = ', '.join(season_list) if isinstance(season_list, list) else str(season_list)
        occasions = ', '.join(occasion_list) if isinstance(occasion_list, list) else str(occasion_list)
        
        text_for_embedding = f"""
        NOTES: {', '.join(perfume['notes'])}
        SCENT_TAGS: {tag_str}
        ACCORDS: {json.dumps(important_tags)}
        SEASON: {seasons}
        OCCASION: {occasions}
        """
        
        texts.append(text_for_embedding.strip())
        perfume_ids.append(perfume['id'])

    # 4. Generate Embeddings
    logger.info(f"Generating embeddings for {len(texts)} items...")
    embeddings_matrix = model.encode(
        texts, 
        batch_size=32, 
        show_progress_bar=True, 
        convert_to_numpy=True
    )

    # 5. Structure Output
    output_embeddings = {}
    for idx, embedding in enumerate(embeddings_matrix):
        pid = perfume_ids[idx]
        output_embeddings[pid] = {
            'embedding': embedding,
            'id': pid
        }

    # 6. Save
    logger.info(f"Saving notes embeddings to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, 'wb') as f:
        pickle.dump(output_embeddings, f)
        
    logger.info("✅ Done! Notes-based embeddings generated successfully.")

if __name__ == "__main__":
    generate_notes_embeddings()
