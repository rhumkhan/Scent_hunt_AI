# config.py
import os
from pathlib import Path

class Config:
    """Configuration settings for ScentHunt AI"""
    
    # Paths
    BASE_DIR = Path(__file__).parent.absolute()
    DATA_DIR = BASE_DIR / "data" / "processed"
    
    # Data files
    PERFUME_DATA_PATH = DATA_DIR / "perfume_data.pkl"
    EMBEDDINGS_PATH = DATA_DIR / "perfume_embeddings.pkl"
    TFIDF_PATH = DATA_DIR / "tfidf_features.pkl"
    
    # Model settings
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384
    
    # Search settings
    DEFAULT_RESULTS = 10
    MAX_RESULTS = 50
    EMBEDDING_WEIGHT = 0.7
    TFIDF_WEIGHT = 0.3
    SEARCH_MULTIPLIER = 3
    
    # API settings
    API_HOST = "0.0.0.0"
    API_PORT = 8000
    
    # Streamlit settings
    STREAMLIT_PORT = 8501
    
    # Tag aliases for filters
    TAG_ALIASES = {
        "longevity": "longevity_score",
        "projection": "projection_level",
        "fresh": "freshness",
        "sweet": "sweetness",
        "spicy": "spiciness",
        "warm": "warmness"
    }
    
    @classmethod
    def check_paths(cls):
        """Check if all required files exist"""
        missing = []
        for path in [cls.PERFUME_DATA_PATH, cls.EMBEDDINGS_PATH, cls.TFIDF_PATH]:
            if not path.exists():
                missing.append(str(path))
        
        if missing:
            raise FileNotFoundError(f"Missing data files: {missing}")
        
        return True