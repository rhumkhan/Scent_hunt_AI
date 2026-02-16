# File: fragrance_model.py
from warnings import filters
import numpy as np
import faiss
from typing import Dict, List, Tuple, Optional
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
from sentence_transformers import SentenceTransformer
import logging
TAG_ALIASES = {
    "longevity": "longevity_score",
    "projection": "projection_level",
    "fresh": "freshness",
    "sweet": "sweetness",
    "spicy": "spiciness"
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_intent(query: str):
    q = query.lower()
    intent_keywords = {
        "dark": ["dark", "deep", "intense", "heavy", "strong"],
        "light": ["light", "subtle", "soft", "gentle", "mild"],
        "fresh": ["fresh", "clean", "citrus", "crisp", "green", "aquatic"],
        "oriental": ["oriental", "amber", "spicy", "warm spices", "exotic"],
        "sweet": ["sweet", "sugar", "vanilla", "caramel", "gourmand"],
        "woody": ["woody", "oak", "cedar", "sandalwood", "pine"],
        "floral": ["floral", "rose", "jasmine", "lily", "violet"],
        "citrus": ["citrus", "orange", "bergamot", "lemon", "grapefruit"],
        "unique": ["unique", "different", "special", "stand out", "rare"],
        "long_lasting": ["long lasting", "longevity", "all day", "lasts long"],
        "strong": ["strong", "powerful", "projection", "beast mode"]
    }
    # Initialize intent dictionary
    intent = {key: False for key in intent_keywords.keys()}

    # Detect traits in query
    for trait, keywords in intent_keywords.items():
        if any(word in q for word in keywords):
            intent[trait] = True

    return intent


class HybridRecommender:
    """Hybrid recommender using TF-IDF + Embeddings + FAISS"""
    
    def __init__(self, embedding_dim: int = 384):
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.tfidf_vectorizer = None
        self.faiss_index = None
        self.perfume_data = None
        self.embeddings = None
        self.notes_embeddings = None
        self.tfidf_matrix = None
        self.id_to_index = {}
        self.index_to_id = {}
        self.notes_id_to_index = {}
        self.notes_index_to_id = {}
        
    def load_data(self, data_path: str, embeddings_path: str, tfidf_path: str, notes_embeddings_path: str = None):
        """Load preprocessed data"""
        logger.info("Loading data...")
        
        # Load perfume data
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        self.perfume_data = data['perfume_data']
        self.tfidf_vectorizer = data['tfidf_vectorizer']
        
        # Load embeddings
        with open(embeddings_path, 'rb') as f:
            self.embeddings = pickle.load(f)
        
        # Load TF-IDF features
        with open(tfidf_path, 'rb') as f:
            tfidf_data = pickle.load(f)
        self.tfidf_matrix = tfidf_data['matrix']
        tfidf_perfume_ids = tfidf_data['perfume_ids']
        
        # Build FAISS index
        self._build_faiss_index()

        # Load Notes Embeddings (New)
        if notes_embeddings_path:
            try:
                with open(notes_embeddings_path, 'rb') as f:
                    self.notes_embeddings = pickle.load(f)
                self._build_notes_faiss_index()
            except Exception as e:
                logger.error(f"Failed to load notes embeddings: {e}")
                self.notes_embeddings = None
        
        # Create mapping
        for idx, pid in enumerate(tfidf_perfume_ids):
            self.id_to_index[pid] = idx
            self.index_to_id[idx] = pid
        
        logger.info(f"Loaded {len(self.perfume_data)} perfumes")
        return True
    
    def _build_faiss_index(self):
        """Build FAISS index for fast similarity search"""
        if not self.embeddings:
            raise ValueError("No embeddings loaded")
        
        # Extract embeddings
        embedding_list = []
        self.faiss_ids = []
        
        for pid, data in self.embeddings.items():
            embedding_list.append(data['embedding'])
            self.faiss_ids.append(pid)
        
        embeddings_array = np.array(embedding_list).astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings_array)
        
        # Create FAISS index
        dimension = embeddings_array.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product = cosine similarity
        self.faiss_index.add(embeddings_array)
        
        logger.info(f"Built FAISS index with {len(self.faiss_ids)} vectors")
    
    def _build_notes_faiss_index(self):
        """Build FAISS index for notes-based similarity search"""
        if not self.notes_embeddings:
            return
        
        # Extract embeddings
        embedding_list = []
        self.notes_faiss_ids = []
        
        for pid, data in self.notes_embeddings.items():
            embedding_list.append(data['embedding'])
            self.notes_faiss_ids.append(pid)
        
        embeddings_array = np.array(embedding_list).astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings_array)
        
        # Create FAISS index
        dimension = embeddings_array.shape[1]
        self.notes_faiss_index = faiss.IndexFlatIP(dimension)
        self.notes_faiss_index.add(embeddings_array)
        
        # Create mapping
        for idx, pid in enumerate(self.notes_faiss_ids):
            self.notes_id_to_index[pid] = idx
            self.notes_index_to_id[idx] = pid
            
        logger.info(f"Built Notes FAISS index with {len(self.notes_faiss_ids)} vectors")
    
    def _detect_query_type(self, query_text: str) -> str:
        """Detect if query is scent-based or context-based"""
        query_lower = query_text.lower()
        
        # Context keywords
        context_keywords = ['summer', 'winter', 'spring', 'fall', 'autumn', 'office', 'work', 'party', 'date', 'night', 'casual', 'formal', 'occasion', 'weather', 'season']
        scent_keywords = ['floral', 'woody', 'citrus', 'fresh', 'spicy', 'sweet', 'vanilla', 'rose', 'musk', 'amber', 'notes', 'scent']
        
        context_count = sum(1 for kw in context_keywords if kw in query_lower)
        scent_count = sum(1 for kw in scent_keywords if kw in query_lower)
        
        return 'context' if context_count > scent_count else 'scent'
    
    def search_by_embedding(self, query_text: str, k: int = 10, filters: Dict = None):
        """Search using semantic embeddings with intelligent index selection"""
        
        # Detect query type
        query_type = self._detect_query_type(query_text)
        use_notes_index = hasattr(self, 'notes_faiss_index') and self.notes_faiss_index is not None and query_type == 'scent'
        #use_perfume_embeddings = hasattr(self,'')
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query_text])[0]
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        faiss.normalize_L2(query_embedding)
        
        # Select index: notes for scent, full for context
        if use_notes_index:
            search_index = self.notes_faiss_index
            search_ids = self.notes_faiss_ids
            logger.info(f"Using NOTES index for scent query: '{query_text}'")
        else:
            search_index = self.faiss_index
            search_ids = self.faiss_ids
            logger.info(f"Using FULL index for context query: '{query_text}'")
        
        # Search FAISS
        distances, indices = search_index.search(query_embedding, k * 3)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(search_ids):
                continue
                
            perfume_id = search_ids[idx]
            perfume_idx = self.id_to_index.get(perfume_id)
            
            if perfume_idx is None:
                continue
            
            # Get perfume data
            perfume = self.perfume_data[perfume_id]
            
            # Apply filters
            if filters and not self._apply_filters(perfume, filters):
                continue
            
            similarity_score = max(0.0, float(distances[0][i]))

            
            results.append({
                'id': perfume_id,
                'name': perfume['name'],
                'brand': perfume['brand'],
                'similarity': similarity_score,
                'notes': perfume['notes'][:5],
                'tags': perfume['custom_tags'],
                'rating': perfume['metadata']['rating']
            })
            
            if len(results) >= k:
                break
        
        # FALLBACK: If notes index returned nothing, try full index
        if not results and use_notes_index:
            logger.warning(f"No results from notes index, retrying with full index")
            distances, indices = self.faiss_index.search(query_embedding, k * 3)
            
            for i, idx in enumerate(indices[0]):
                if idx < 0 or idx >= len(self.faiss_ids):
                    continue
                    
                perfume_id = self.faiss_ids[idx]
                perfume_idx = self.id_to_index.get(perfume_id)
                
                if perfume_idx is None:
                    continue
                
                perfume = self.perfume_data[perfume_id]
                
                if filters and not self._apply_filters(perfume, filters):
                    continue
                
                similarity_score = max(0.0, float(distances[0][i]))
                
                results.append({
                    'id': perfume_id,
                    'name': perfume['name'],
                    'brand': perfume['brand'],
                    'similarity': similarity_score,
                    'notes': perfume['notes'][:5],
                    'tags': perfume['custom_tags'],
                    'rating': perfume['metadata']['rating']
                })
                
                if len(results) >= k:
                    break
        
        return sorted(results, key=lambda x: x['similarity'], reverse=True)
    
    def search_by_tfidf(self, query_text: str, k: int = 10, filters: Dict = None):
        """Search using TF-IDF (keyword matching)"""
        if not self.tfidf_vectorizer:
            return []
    
        # Transform query
        query_vector = self.tfidf_vectorizer.transform([query_text])
    
        # Calculate similarity
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
    
        # Get top candidate indices (take more than k to allow filtering)
        top_indices = similarities.argsort()[-k*3:][::-1]
    
        results = []
        for idx in top_indices:
            perfume_id = self.index_to_id.get(idx)
            if perfume_id is None:
                continue    

            perfume = self.perfume_data.get(perfume_id)
            if perfume is None:
                continue

            # Apply filters
            if filters and not self._apply_filters(perfume, filters):
                continue

            results.append({
                'id': perfume_id,   # ✅ correct ID
                'name': perfume['name'],
                'brand': perfume['brand'],
                'similarity': float(similarities[idx]),
                'notes': perfume['notes'][:5],
                'tags': perfume['custom_tags'],
                'rating': perfume['metadata']['rating']
            })

            # Stop once we have k results
            if len(results) >= k:
                break
    
        return results

    
    def hybrid_search(self, query_text: str, k: int = 10, filters: Dict = None, 
                        embedding_weight: float = 0.7):
        """Hybrid search combining embeddings and TF-IDF"""
        # Get results from both methods
        embedding_results = self.search_by_embedding(query_text, k * 2, filters)
        tfidf_results = self.search_by_tfidf(query_text, k * 2, filters)
        
        # Combine scores
        combined_scores = {}
        
        # Process embedding results
        for result in embedding_results:
            pid = result['id']
            combined_scores[pid] = {
                'data': result,
                'embedding_score': result['similarity'],
                'tfidf_score': 0
            }
        
        # Process TF-IDF results
        for result in tfidf_results:
            pid = result['id']
            if pid in combined_scores:
                combined_scores[pid]['tfidf_score'] = result['similarity']
            else:
                combined_scores[pid] = {
                    'data': result,
                    'embedding_score': 0,
                    'tfidf_score': result['similarity']
                }
        
        # Calculate combined scores
        final_results = []
        for pid, scores in combined_scores.items():
            combined_score = (
                scores['embedding_score'] * embedding_weight +
                scores['tfidf_score'] * (1 - embedding_weight)
            )
            
            result_data = scores['data'].copy()
            result_data['similarity'] = combined_score
            result_data['method'] = 'hybrid'
            
            final_results.append(result_data)
        
        # Return top k results
        final_results.sort(key=lambda x: x['similarity'], reverse=True)

        intent = parse_intent(query_text)
        final_results = HybridRecommender.rerank_results(final_results, intent)

        return final_results[:k]

    
    #@staticmethod
    #def rerank_results(results, intent):
        for r in results:
            tags = r.get("tags", {})
            bonus = 0.0

            if intent["dark"]:
                bonus += tags.get("warmness", 0) * 0.15
                bonus += tags.get("woody", 0) * 0.1

            if intent["oriental"]:
                bonus += tags.get("spiciness", 0) * 0.15

            if intent["long_lasting"]:
                bonus += tags.get("longevity_score", 0) * 0.2
                
            if intent["unique"]:
                bonus += tags.get("uniqueness",0) * 0.2
            
            if intent["fresh"]:
                bonus += tags.get("freshness", 0) * 0.2
                bonus += tags.get("citrus", 0) * 0.1

            r["similarity"] += bonus

        return sorted(results, key=lambda x: x["similarity"], reverse=True)

    @staticmethod
    def rerank_results(results, intent: dict):
        """
        Rerank perfumes based on detected intent traits.
        Applies a multiplicative bonus to similarity for matching traits.
        """
        # Define trait weights for reranking
        trait_weights = {
            "dark": [("warmness", 0.15), ("woody", 0.1)],
            "light": [("projection_level", -0.1)],  # lower projection boosts light
            "fresh": [("freshness", 0.2), ("citrus", 0.1), ("aquatic", 0.1)],
            "oriental": [("spiciness", 0.15), ("oriental", 0.1)],
            "sweet": [("sweetness", 0.15), ("gourmand", 0.1)],
            "floral": [("floral", 0.15)],
            "woody": [("woody", 0.15)],
            "citrus": [("citrus", 0.15)],
            "unique": [("uniqueness", 0.2)],
            "long_lasting": [("longevity_score", 0.2)],
            "strong": [("projection_level", 0.15)]
        }

        for r in results:
            tags = r.get("tags", {})
            bonus_multiplier = 1.0

            # Apply bonuses for each detected trait
            for trait, is_present in intent.items():
                if is_present and trait in trait_weights:
                    for tag_name, weight in trait_weights[trait]:
                        tag_value = tags.get(tag_name, 0)
                        #If weight is negative (for traits like light), decrease score
                        bonus_multiplier += tag_value * weight

            # Cap bonus multiplier to avoid unrealistic inflation
            bonus_multiplier = min(bonus_multiplier, 1.5)

            # Apply bonus to similarity
            r["similarity"] = min(r.get("similarity", 0) * bonus_multiplier, 1.0)
            r["rerank_bonus"] = bonus_multiplier - 1.0  # store for transparency

        # Sort final results by updated similarity
        return sorted(results, key=lambda x: x["similarity"], reverse=True)



    def find_similar(self, perfume_id: int, k: int = 10):
        """Find similar perfumes based on SCENT NOTES only"""
        # Prefer the specialized notes index if available
        use_notes_index = hasattr(self, 'notes_faiss_index') and self.notes_faiss_index is not None
        
        if use_notes_index:
            if perfume_id not in self.notes_embeddings:
                return []
            perfume_embedding = self.notes_embeddings[perfume_id]['embedding']
            search_index = self.notes_faiss_index
            search_ids = self.notes_faiss_ids
        else:
            # Fallback to general embedding
            if perfume_id not in self.embeddings:
                return []
            perfume_embedding = self.embeddings[perfume_id]['embedding']
            search_index = self.faiss_index
            search_ids = self.faiss_ids
            
        perfume_embedding = perfume_embedding.astype('float32').reshape(1, -1)
        faiss.normalize_L2(perfume_embedding)
        
        # Search FAISS
        distances, indices = search_index.search(perfume_embedding, k + 1)  # +1 to exclude self
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(search_ids):
                continue
            
            similar_id = search_ids[idx]
            
            # Skip the perfume itself
            if similar_id == perfume_id:
                continue
            
            # Get perfume data
            similar_perfume = self.perfume_data[similar_id]
            
            results.append({
                'id': similar_id,
                'name': similar_perfume['name'],
                'brand': similar_perfume['brand'],
                'similarity': max(0.0, float(distances[0][i])),
                'notes': similar_perfume['notes'][:5],
                'tags': similar_perfume['custom_tags']
            })
            
            if len(results) >= k:
                break
        
        return results
    
    def _apply_filters(self, perfume: Dict, filters: Dict) -> bool:
        """Apply tag and metadata filters to perfume"""
        if not filters:
            return True

        for filter_key, filter_value in filters.items():
            actual_key = TAG_ALIASES.get(filter_key, filter_key)

            # Metadata filters
            if filter_key in ["gender", "season"]:
                perfume_value = perfume['metadata'].get(filter_key)
                if perfume_value is None:
                    return False

                # Allow multiple acceptable values
                if isinstance(filter_value, (list, tuple)):
                    # Normalize values to lowercase for comparison
                    acceptable_values = [str(v).lower() for v in filter_value]
                    if str(perfume_value).lower() not in acceptable_values:
                        return False
                else:
                    if str(perfume_value).lower() != str(filter_value).lower():
                        return False
                continue

            # Tag filters
            if actual_key not in perfume['custom_tags']:
                return False

            perfume_value = perfume['custom_tags'][actual_key]

            if isinstance(filter_value, (list, tuple)):
                if len(filter_value) == 2:
                    min_val, max_val = filter_value
                    if not (min_val <= perfume_value <= max_val):
                        return False
                else:
                    min_val = filter_value[0]
                    if perfume_value < min_val:
                        return False
            else:
                if perfume_value != filter_value:
                    return False

        return True


    def get_perfume_details(self, perfume_id: int):
        """Get detailed information about a perfume"""
        if perfume_id not in self.perfume_data:
            return None
        
        perfume = self.perfume_data[perfume_id]
        
        # Calculate some derived metrics
        tags = perfume['custom_tags']
        
        # Create fragrance profile
        profile = {
            'fresh': tags.get('freshness', 0.5),
            'spicy': tags.get('spiciness', 0.5),
            'sweet': tags.get('sweetness', 0.5),
            'woody': tags.get('woody', 0.5),
            'floral': tags.get('floral', 0.5),
            'citrus': tags.get('citrus', 0.5)
        }
        
        # Determine best for
        best_for = []
        if profile['fresh'] > 0.7:
            best_for.append("Summer")
        if tags.get('warmness', 0) > 0.7:
            best_for.append("Winter")
        if tags.get('versatility', 0) > 0.6:
            best_for.append("All Seasons")
        
        # Determine occasions
        occasions = []
        if tags.get('projection_level', 0) < 0.4:
            occasions.append("Office")
        if tags.get('compliment_factor', 0) > 0.6:
            occasions.append("Date Night")
        if tags.get('versatility', 0) > 0.5:
            occasions.append("Casual")
        
        details = {
            'id': perfume_id,
            'name': perfume['name'],
            'brand': perfume['brand'],
            'notes': perfume['notes'],
            'description': perfume['description'],
            'metadata': perfume['metadata'],
            'tags': perfume['custom_tags'],
            'profile': profile,
            'best_for': best_for if best_for else ["Versatile"],
            'occasions': occasions if occasions else ["All Occasions"],
            'performance': {
                'longevity': tags.get('longevity_score', 0.5),
                'projection': tags.get('projection_level', 0.5),
                'sillage': tags.get('sillage_score', 0.5)
            }
        }
        
        return details