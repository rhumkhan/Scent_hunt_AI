# File: data_pipeline.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
import json
from typing import Dict, List, Tuple, Any
import pickle
import re
from collections import Counter
import logging
import ast
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FragranceDataProcessor:
    def __init__(self):
        self.tfidf_vectorizer = None
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.perfume_data = None
        self.df = None
        
    def load_and_structure_data(self, csv_path: str):
        """Load perfume dataset and structure it with actual columns"""
        logger.info(f"Loading data from {csv_path}")
        
        try:
            # Read CSV
            self.df = pd.read_csv(csv_path)
            logger.info(f"Loaded {len(self.df)} records")
            logger.info(f"Columns: {list(self.df.columns)}")
            
            # Basic data cleaning
            self._clean_data()
            
            # Create structured dataset
            structured_data = []
            
            for idx, row in self.df.iterrows():
                try:
                    perfume = {
                        'id': idx,
                        'name': self._get_name(row),
                        'brand': self._get_brand(row),
                        'notes': self._parse_notes(row.get('notes', '')),
                        'description': self._get_description(row),
                        'reviews': self._parse_reviews(row.get('reviews', '')),
                        'custom_tags': self._generate_custom_tags(row, idx),
                        'metadata': {
                            'gender': self._get_gender(row),
                            'rating': self._get_rating(row),
                            'rating_count': self._get_rating_count(row),
                            'num_reviews': self._get_num_reviews(row),
                            'num_notes': self._get_num_notes(row),
                            'popularity_score': self._get_popularity_score(row),
                            'url': str(row.get('url', '')),
                            'season': self._infer_season(row),
                            'occasion': self._infer_occasion(row),
                            'longevity': self._estimate_longevity(row),
                            'projection': self._estimate_projection(row),
                            'sillage': self._estimate_sillage(row),
                            'compliment_score': self._estimate_compliment_score(row)
                        }
                    }
                    structured_data.append(perfume)
                    
                    # Log progress
                    if idx % 10000 == 0 and idx > 0:
                        logger.info(f"Processed {idx} records")
                        
                except Exception as e:
                    logger.warning(f"Error processing row {idx}: {str(e)}")
                    continue
            
            self.perfume_data = structured_data
            logger.info(f"Successfully structured {len(self.perfume_data)} perfumes")
            
            # Dataset statistics
            self._log_dataset_stats()
            
            return self.perfume_data
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def _clean_data(self):
        """Clean and preprocess the raw data"""
        logger.info("Cleaning data...")
        
        # Fill missing values
        self.df['notes'] = self.df['notes'].fillna('')
        self.df['description'] = self.df['description'].fillna('')
        self.df['brand'] = self.df['brand'].fillna('Unknown')
        self.df['title'] = self.df['title'].fillna('Unknown')
        self.df['gender'] = self.df['gender'].fillna('unisex')
        
        # Convert rating to numeric
        self.df['rating'] = pd.to_numeric(self.df['rating'], errors='coerce').fillna(0)
        
        # Convert counts to numeric
        for col in ['rating_count', 'num_reviews', 'num_notes']:
            self.df[col] = pd.to_numeric(self.df[col], errors='coerce').fillna(0)
        
        # Clean popularity score
        self.df['popularity_score'] = pd.to_numeric(
            self.df['popularity_score'], errors='coerce'
        ).fillna(0)
        
        # Clean text fields
        text_columns = ['notes', 'description', 'title', 'brand']
        for col in text_columns:
            self.df[col] = self.df[col].astype(str).str.strip()
        
        logger.info("Data cleaning complete")
    
    def _get_name(self, row) -> str:
        """Get perfume name from title"""
        name = str(row.get('title', '')).strip()
        if name and name != 'Unknown':
            # Clean up common issues
            name = re.sub(r'\s+', ' ', name)  # Remove extra spaces
            name = name.replace('  ', ' ')
            return name
        return f"Perfume_{row.name}"
    
    def _get_brand(self, row) -> str:
        """Get brand name"""
        brand = str(row.get('brand', '')).strip()
        if brand and brand != 'Unknown':
            return brand
        # Try to extract from title
        title = str(row.get('title', ''))
        # Common brand patterns
        common_brands = ['Chanel', 'Dior', 'Gucci', 'Versace', 'Prada', 
                        'Armani', 'Dolce', 'Givenchy', 'Yves', 'Tom Ford',
                        'Creed', 'Maison', 'Jo Malone', 'Byredo', 'Le Labo']
        for brand_name in common_brands:
            if brand_name.lower() in title.lower():
                return brand_name
        return 'Unknown'
    
    def _parse_notes(self, notes_str: str) -> List[str]:
        """Parse fragrance notes from string"""
        if pd.isna(notes_str) or not str(notes_str).strip():
            return []
        
        try:
            notes_str = str(notes_str).strip()
            
            # Handle different formats
            # If it looks like a list string (e.g., "['note1', 'note2']")
            if notes_str.startswith('[') and notes_str.endswith(']'):
                try:
                    notes_list = ast.literal_eval(notes_str)
                    if isinstance(notes_list, list):
                        cleaned_notes = []
                        for note in notes_list:
                            note_str = str(note).strip()
                            if note_str and note_str.lower() not in ['', 'none', 'nan']:
                                cleaned_notes.append(note_str)
                        return cleaned_notes[:15]  # Limit to 15 notes
                except:
                    pass
            
            # Handle comma/pipe/semicolon separated
            separators = [',', '|', ';', '/', '•', '-']
            for sep in separators:
                if sep in notes_str:
                    notes = [n.strip() for n in notes_str.split(sep)]
                    cleaned = [n for n in notes if n and len(n) > 1]
                    if cleaned:
                        return cleaned[:15]
            
            # Try splitting by spaces for single string
            notes = notes_str.split()
            if len(notes) <= 10:  # If it's a short list
                return [n.strip() for n in notes if len(n.strip()) > 1]
            
            return []
            
        except Exception as e:
            logger.debug(f"Error parsing notes: {str(e)}")
            return []
    
    def _get_description(self, row) -> str:
        """Get description text"""
        desc = str(row.get('description', '')).strip()
        if desc and desc.lower() not in ['', 'nan', 'none']:
            return desc
        return ''
    
    def _parse_reviews(self, reviews_str: str) -> List[Dict]:
        """Parse reviews if available"""
        if pd.isna(reviews_str) or not str(reviews_str).strip():
            return []
        
        try:
            reviews_str = str(reviews_str)
            # Simple parsing - in reality you'd need more complex parsing
            # This is a placeholder
            if len(reviews_str) < 500:  # Likely not actual reviews
                return []
            
            # Split by common review separators
            reviews = []
            # This is simplified - actual implementation would parse structured review data
            return reviews
        except:
            return []
    
    def _get_gender(self, row) -> str:
        """Get gender classification"""
        gender = str(row.get('gender', 'unisex')).strip().lower()
        if gender in ['male', 'female', 'unisex']:
            return gender
        
        # Infer from name/description
        name_desc = f"{row.get('title', '')} {row.get('description', '')}".lower()
        male_terms = ['pour homme', 'for men', 'masculine', 'homme']
        female_terms = ['pour femme', 'for women', 'feminine', 'femme']
        
        if any(term in name_desc for term in male_terms):
            return 'male'
        elif any(term in name_desc for term in female_terms):
            return 'female'
        
        return 'unisex'
    
    def _get_rating(self, row) -> float:
        """Get normalized rating (0-1 scale)"""
        rating = row.get('rating', 0)
        if pd.notna(rating):
            try:
                rating = float(rating)
                # Assume rating is 0-5, convert to 0-1
                return min(max(rating / 5.0, 0.0), 1.0)
            except:
                return 0.0
        return 0.0
    
    def _get_rating_count(self, row) -> int:
        """Get rating count"""
        count = row.get('rating_count', 0)
        if pd.notna(count):
            try:
                return int(count)
            except:
                return 0
        return 0
    
    def _get_num_reviews(self, row) -> int:
        """Get number of reviews"""
        count = row.get('num_reviews', 0)
        if pd.notna(count):
            try:
                return int(count)
            except:
                return 0
        return 0
    
    def _get_num_notes(self, row) -> int:
        """Get number of notes"""
        count = row.get('num_notes', 0)
        if pd.notna(count):
            try:
                return int(count)
            except:
                # Count from parsed notes
                return len(self._parse_notes(row.get('notes', '')))
        return 0
    
    def _get_popularity_score(self, row) -> float:
        """Get normalized popularity score"""
        score = row.get('popularity_score', 0)
        if pd.notna(score):
            try:
                score = float(score)
                # Normalize to 0-1 (assuming reasonable range)
                if score > 1000:  # If very large numbers
                    return min(score / 10000.0, 1.0)
                return min(max(score / 100.0, 0.0), 1.0)
            except:
                # Estimate from rating and reviews
                rating = self._get_rating(row)
                num_reviews = self._get_num_reviews(row)
                review_factor = min(num_reviews / 100.0, 1.0)
                return (rating * 0.7 + review_factor * 0.3)
        return 0.0
    
    def _generate_custom_tags(self, row, idx: int) -> Dict[str, float]:
        """Generate custom tags based on available data"""
        try:
            notes_str = str(row.get('notes', '')).lower()
            description = str(row.get('description', '')).lower()
            rating = self._get_rating(row)
            popularity = self._get_popularity_score(row)
            num_notes = self._get_num_notes(row)
            
            tags = {
                'freshness': self._calculate_freshness_score(notes_str, description),
                'spiciness': self._calculate_spiciness_score(notes_str, description),
                'warmness': self._calculate_warm_score(notes_str, description),
                'sweetness': self._calculate_sweetness_score(notes_str, description),
                'woody': self._calculate_woody_score(notes_str),
                'floral': self._calculate_floral_score(notes_str),
                'citrus': self._calculate_citrus_score(notes_str),
                'aquatic': self._calculate_aquatic_score(notes_str),
                'oriental': self._calculate_oriental_score(notes_str),
                'gourmand': self._calculate_gourmand_score(notes_str),
                'versatility': self._calculate_versatility(notes_str),
                'compliment_factor': self._calculate_compliment_factor(rating, popularity, notes_str),
                'heat_resistance': self._calculate_heat_resistance(notes_str),
                'projection_level': self._estimate_projection_from_notes(notes_str),
                'longevity_score': self._estimate_longevity_from_notes(notes_str),
                'sillage_score': self._estimate_sillage_from_notes(notes_str),
                'mass_appeal': self._calculate_mass_appeal(rating, popularity, notes_str),
                'uniqueness': self._calculate_uniqueness(notes_str, num_notes),
                'quality_score': rating,
                'popularity': popularity,
                'complexity': min(num_notes / 15.0, 1.0)  # Based on number of notes
            }
            
            # Normalize all scores to 0-1
            for key in tags:
                tags[key] = round(min(max(tags[key], 0.0), 1.0), 3)
            
            return tags
            
        except Exception as e:
            logger.warning(f"Error generating tags for row {idx}: {str(e)}")
            return self._get_default_tags()
    
    def _calculate_freshness_score(self, notes: str, description: str) -> float:
        """Calculate freshness based on notes and description"""
        fresh_notes = ['citrus', 'lemon', 'lime', 'bergamot', 'grapefruit',
                      'orange', 'mandarin', 'neroli', 'verbena',
                      'aquatic', 'marine', 'ozonic', 'water', 'sea',
                      'green', 'grass', 'leaf', 'galbanum', 'violet leaf',
                      'mint', 'peppermint', 'spearmint', 'basil', 'tarragon']
        
        note_score = sum(1 for note in fresh_notes if note in notes) / max(len(fresh_notes), 1) * 2
        
        # Check description for freshness indicators
        fresh_words = ['fresh', 'clean', 'crisp', 'bright', 'airy', 'light',
                      'sparkling', 'refreshing', 'invigorating', 'cool']
        desc_score = sum(1 for word in fresh_words if word in description) / max(len(fresh_words), 1)
        
        combined = (note_score * 0.7 + desc_score * 0.3)
        return min(combined, 1.0)
    
    def _calculate_spiciness_score(self, notes: str, description: str) -> float:
        """Calculate spiciness score"""
        spice_notes = ['pepper', 'black pepper', 'pink pepper', 'cinnamon',
                      'clove', 'ginger', 'cardamom', 'nutmeg', 'saffron',
                      'incense', 'frankincense', 'myrrh', 'labdanum',
                      'oud', 'agarwood', 'leather', 'tobacco', 'birch tar']
        
        note_score = sum(1 for note in spice_notes if note in notes) / max(len(spice_notes), 1) * 2
        
        spicy_words = ['spicy', 'warm', 'rich', 'intense', 'bold', 'powerful',
                      'smoky', 'woody', 'aromatic', 'resinous']
        desc_score = sum(1 for word in spicy_words if word in description) / max(len(spicy_words), 1)
        
        combined = (note_score * 0.8 + desc_score * 0.2)
        return min(combined, 1.0)
    
    def _calculate_warm_score(self, notes: str, description: str) -> float:
        """Calculate warmness score"""
        warm_notes = ['amber', 'vanilla', 'tonka bean', 'benzoin',
                     'sandalwood', 'cedar', 'vetiver', 'patchouli',
                     'musk', 'cashmeran', 'caramel', 'honey',
                     'chocolate', 'coffee', 'rum', 'whiskey']
        
        note_score = sum(1 for note in warm_notes if note in notes) / max(len(warm_notes), 1) * 1.5
        
        warm_words = ['warm', 'cozy', 'comforting', 'creamy', 'soft',
                     'smooth', 'velvety', 'golden', 'ambery']
        desc_score = sum(1 for word in warm_words if word in description) / max(len(warm_words), 1)
        
        combined = (note_score * 0.8 + desc_score * 0.2)
        return min(combined, 1.0)
    
    def _calculate_sweetness_score(self, notes: str, description: str) -> float:
        """Calculate sweetness score"""
        sweet_notes = ['vanilla', 'caramel', 'honey', 'chocolate', 'sugar',
                      'cotton candy', 'praline', 'toffee', 'maple',
                      'butterscotch', 'fruit', 'berry', 'jam', 'syrup',
                      'marshmallow', 'nougat', 'tiramisu']
        
        note_score = sum(1 for note in sweet_notes if note in notes) / max(len(sweet_notes), 1) * 1.5
        
        sweet_words = ['sweet', 'gourmand', 'delicious', 'edible', 'yummy',
                      'dessert', 'sugary', 'candy', 'fruity']
        desc_score = sum(1 for word in sweet_words if word in description) / max(len(sweet_words), 1)
        
        combined = (note_score * 0.8 + desc_score * 0.2)
        return min(combined, 1.0)
    
    def _calculate_woody_score(self, notes: str) -> float:
        """Calculate woody character"""
        woody_notes = ['sandalwood', 'cedar', 'oak', 'pine', 'fir',
                      'vetiver', 'patchouli', 'oud', 'agarwood',
                      'birch', 'guaiac wood', 'ebony', 'mahogany',
                      'cypress', 'juniper']
        
        note_score = sum(1 for note in woody_notes if note in notes) / max(len(woody_notes), 1) * 1.5
        return min(note_score, 1.0)
    
    def _calculate_floral_score(self, notes: str) -> float:
        """Calculate floral character"""
        floral_notes = ['rose', 'jasmine', 'lily', 'lily of the valley',
                       'orchid', 'peony', 'violet', 'lavender',
                       'neroli', 'orange blossom', 'ylang-ylang',
                       'tuberose', 'gardenia', 'freesia', 'magnolia',
                       'carnation', 'iris', 'orchid']
        
        note_score = sum(1 for note in floral_notes if note in notes) / max(len(floral_notes), 1) * 1.5
        return min(note_score, 1.0)
    
    def _calculate_citrus_score(self, notes: str) -> float:
        """Calculate citrus character"""
        citrus_notes = ['lemon', 'lime', 'orange', 'bergamot',
                       'grapefruit', 'mandarin', 'tangerine',
                       'citron', 'yuzu', 'pomelo', 'clementine']
        
        note_score = sum(1 for note in citrus_notes if note in notes) / max(len(citrus_notes), 1) * 1.5
        return min(note_score, 1.0)
    
    def _calculate_aquatic_score(self, notes: str) -> float:
        """Calculate aquatic character"""
        aquatic_notes = ['aquatic', 'marine', 'ozonic', 'water',
                        'sea', 'ocean', 'calone', 'seaweed',
                        'salt', 'briny', 'breezy']
        
        note_score = sum(1 for note in aquatic_notes if note in notes) / max(len(aquatic_notes), 1) * 1.5
        return min(note_score, 1.0)
    
    def _calculate_oriental_score(self, notes: str) -> float:
        """Calculate oriental character"""
        oriental_notes = ['oud', 'agarwood', 'amber', 'incense',
                         'frankincense', 'myrrh', 'labdanum',
                         'patchouli', 'sandalwood', 'spice']
        
        note_score = sum(1 for note in oriental_notes if note in notes) / max(len(oriental_notes), 1) * 1.5
        return min(note_score, 1.0)
    
    def _calculate_gourmand_score(self, notes: str) -> float:
        """Calculate gourmand character"""
        gourmand_notes = ['vanilla', 'caramel', 'chocolate', 'coffee',
                         'honey', 'praline', 'toffee', 'maple',
                         'butterscotch', 'tiramisu', 'cinnamon',
                         'nutmeg', 'cocoa']
        
        note_score = sum(1 for note in gourmand_notes if note in notes) / max(len(gourmand_notes), 1) * 1.5
        return min(note_score, 1.0)
    
    def _calculate_versatility(self, notes: str) -> float:
        """Calculate versatility score"""
        # Versatile perfumes have balanced notes
        categories = {
            'fresh': self._calculate_freshness_score(notes, ''),
            'warm': self._calculate_warm_score(notes, ''),
            'sweet': self._calculate_sweetness_score(notes, ''),
            'woody': self._calculate_woody_score(notes)
        }
        
        # Calculate how balanced the scores are
        values = list(categories.values())
        mean_val = np.mean(values)
        
        # Lower variance = more balanced = more versatile
        variance = np.var(values)
        versatility = 1.0 - min(variance * 2, 1.0)
        
        # Boost if has both fresh and warm elements
        if categories['fresh'] > 0.3 and categories['warm'] > 0.3:
            versatility = min(versatility * 1.2, 1.0)
        
        return versatility
    
    def _calculate_compliment_factor(self, rating: float, popularity: float, notes: str) -> float:
        """Calculate compliment factor"""
        # Notes that tend to get compliments
        compliment_notes = ['vanilla', 'sandalwood', 'clean musk', 'bergamot',
                          'tonka bean', 'amber', 'light floral', 'citrus']
        
        has_compliment_notes = any(note in notes for note in compliment_notes)
        
        # Base score from rating and popularity
        base_score = (rating * 0.6 + popularity * 0.4)
        
        # Boost if has compliment notes
        if has_compliment_notes:
            base_score = min(base_score * 1.2, 1.0)
        
        # Boost if fresh and pleasant
        freshness = self._calculate_freshness_score(notes, '')
        if freshness > 0.6:
            base_score = min(base_score * 1.1, 1.0)
        
        return base_score
    
    def _calculate_heat_resistance(self, notes: str) -> float:
        """Calculate heat resistance"""
        fresh_score = self._calculate_freshness_score(notes, '')
        citrus_score = self._calculate_citrus_score(notes)
        aquatic_score = self._calculate_aquatic_score(notes)
        
        # Fresh scents do better in heat
        heat_score = (fresh_score * 0.4 + citrus_score * 0.4 + aquatic_score * 0.2)
        
        # Heavy oriental scents do worse in heat
        oriental_score = self._calculate_oriental_score(notes)
        gourmand_score = self._calculate_gourmand_score(notes)
        
        if oriental_score > 0.7 or gourmand_score > 0.7:
            heat_score *= 0.7
        
        return min(heat_score, 1.0)
    
    def _estimate_projection_from_notes(self, notes: str) -> float:
        """Estimate projection from notes"""
        strong_notes = ['oud', 'patchouli', 'incense', 'animalic',
                       'civet', 'castoreum', 'hyraceum', 'leather',
                       'tobacco', 'smoke', 'birch tar']
        
        weak_notes = ['citrus', 'aquatic', 'ozonic', 'light floral',
                     'tea', 'white musk', 'clean musk']
        
        strong_count = sum(1 for note in strong_notes if note in notes)
        weak_count = sum(1 for note in weak_notes if note in notes)
        
        base_score = 0.5
        if strong_count > 0:
            base_score += min(strong_count * 0.15, 0.4)
        if weak_count > 0:
            base_score -= min(weak_count * 0.1, 0.3)
        
        return min(max(base_score, 0.2), 1.0)
    
    def _estimate_longevity_from_notes(self, notes: str) -> float:
        """Estimate longevity from notes"""
        base_notes = ['musk', 'amber', 'patchouli', 'sandalwood',
                     'cedar', 'vetiver', 'vanilla', 'tonka bean',
                     'oud', 'leather', 'resin']
        
        top_notes = ['citrus', 'bergamot', 'lemon', 'grapefruit',
                    'green notes', 'alcohol']
        
        base_count = sum(1 for note in base_notes if note in notes)
        top_count = sum(1 for note in top_notes if note in notes)
        
        longevity = 0.3  # Base
        longevity += min(base_count * 0.1, 0.5)
        longevity -= min(top_count * 0.05, 0.2)
        
        return min(max(longevity, 0.2), 1.0)
    
    def _estimate_sillage_from_notes(self, notes: str) -> float:
        """Estimate sillage from notes"""
        # Similar to projection but slightly different
        sillage_notes = ['white floral', 'tuberose', 'jasmine', 'ylang-ylang',
                        'patchouli', 'oud', 'incense', 'animalic']
        
        count = sum(1 for note in sillage_notes if note in notes)
        
        base_score = 0.4
        if count > 0:
            base_score += min(count * 0.15, 0.5)
        
        return min(base_score, 1.0)
    
    def _calculate_mass_appeal(self, rating: float, popularity: float, notes: str) -> float:
        """Calculate mass appeal"""
        # Fresh, clean scents have broader appeal
        freshness = self._calculate_freshness_score(notes, '')
        versatility = self._calculate_versatility(notes)
        
        appeal = (
            rating * 0.3 +
            popularity * 0.3 +
            freshness * 0.2 +
            versatility * 0.2
        )
        
        return min(appeal, 1.0)
    
    def _calculate_uniqueness(self, notes: str, num_notes: int) -> float:
        """Calculate uniqueness score"""
        common_notes = ['bergamot', 'lemon', 'orange', 'rose', 'jasmine',
                       'patchouli', 'vanilla', 'sandalwood', 'musk',
                       'cedar', 'amber', 'tonka bean', 'vetiver']
        
        note_list = [n.lower().strip() for n in notes.split(',') if n.strip()]
        if not note_list:
            return 0.3
        
        # Count uncommon notes
        uncommon_count = sum(1 for note in note_list if note not in common_notes)
        uniqueness = uncommon_count / len(note_list)
        
        # Boost if has many notes (complex)
        if num_notes > 10:
            uniqueness = min(uniqueness * 1.3, 1.0)
        
        return min(max(uniqueness, 0.1), 1.0)
    
    def _infer_season(self, row) -> List[str]:
        """Infer suitable seasons from notes"""
        notes = str(row.get('notes', '')).lower()
        
        seasonal_scores = {
            'Spring': 0,
            'Summer': 0,
            'Fall': 0,
            'Winter': 0
        }
        
        # Spring: floral, fresh, green
        if any(note in notes for note in ['floral', 'green', 'lily', 'peony']):
            seasonal_scores['Spring'] += 2
        if self._calculate_freshness_score(notes, '') > 0.6:
            seasonal_scores['Spring'] += 1
            seasonal_scores['Summer'] += 2
        
        # Summer: citrus, aquatic, light
        if self._calculate_citrus_score(notes) > 0.5:
            seasonal_scores['Summer'] += 2
        if self._calculate_aquatic_score(notes) > 0.5:
            seasonal_scores['Summer'] += 2
        
        # Fall: spicy, warm, woody
        if self._calculate_spiciness_score(notes, '') > 0.5:
            seasonal_scores['Fall'] += 2
        if self._calculate_warm_score(notes, '') > 0.6:
            seasonal_scores['Fall'] += 1
            seasonal_scores['Winter'] += 2
        
        # Winter: oriental, gourmand, heavy
        if self._calculate_oriental_score(notes) > 0.6:
            seasonal_scores['Winter'] += 2
        if self._calculate_gourmand_score(notes) > 0.6:
            seasonal_scores['Winter'] += 2
        
        # Get seasons with score > 0
        suitable_seasons = [season for season, score in seasonal_scores.items() if score > 0]
        
        if not suitable_seasons:
            # Default based on freshness
            freshness = self._calculate_freshness_score(notes, '')
            if freshness > 0.6:
                return ['Spring', 'Summer']
            else:
                return ['Fall', 'Winter']
        
        return suitable_seasons
    
    def _infer_occasion(self, row) -> List[str]:
        """Infer suitable occasions"""
        notes = str(row.get('notes', '')).lower()
        description = str(row.get('description', '')).lower()
        
        occasions = []
        
        # Office: fresh, clean, subtle
        freshness = self._calculate_freshness_score(notes, description)
        projection = self._estimate_projection_from_notes(notes)
        if freshness > 0.5 and projection < 0.6:
            occasions.append('Office')
        
        # Date: warm, sweet, sensual
        warmness = self._calculate_warm_score(notes, description)
        sweetness = self._calculate_sweetness_score(notes, description)
        if warmness > 0.5 or sweetness > 0.5:
            occasions.append('Date/Night')
        
        # Casual: versatile, fresh, easy-going
        versatility = self._calculate_versatility(notes)
        if versatility > 0.6:
            occasions.append('Casual/Daily')
        
        # Formal: sophisticated, woody, oriental
        woody = self._calculate_woody_score(notes)
        oriental = self._calculate_oriental_score(notes)
        if (woody > 0.6 and oriental > 0.4) or 'formal' in description:
            occasions.append('Formal/Special')
        
        # Party: strong projection, sweet, attention-grabbing
        if projection > 0.7 and (sweetness > 0.5 or self._calculate_compliment_factor(0.5, 0.5, notes) > 0.6):
            occasions.append('Party/Evening')
        
        if not occasions:
            occasions.append('Versatile/All Occasions')
        
        return occasions[:3]  # Limit to top 3
    
    def _estimate_longevity(self, row) -> float:
        """Estimate longevity from available data"""
        notes = str(row.get('notes', '')).lower()
        return self._estimate_longevity_from_notes(notes)
    
    def _estimate_projection(self, row) -> float:
        """Estimate projection from available data"""
        notes = str(row.get('notes', '')).lower()
        return self._estimate_projection_from_notes(notes)
    
    def _estimate_sillage(self, row) -> float:
        """Estimate sillage from available data"""
        notes = str(row.get('notes', '')).lower()
        return self._estimate_sillage_from_notes(notes)
    
    def _estimate_compliment_score(self, row) -> float:
        """Estimate compliment score"""
        notes = str(row.get('notes', '')).lower()
        rating = self._get_rating(row)
        popularity = self._get_popularity_score(row)
        return self._calculate_compliment_factor(rating, popularity, notes)
    
    def _get_default_tags(self) -> Dict[str, float]:
        """Return default tags"""
        return {tag: 0.5 for tag in [
            'freshness', 'spiciness', 'warmness', 'sweetness', 'woody',
            'floral', 'citrus', 'aquatic', 'oriental', 'gourmand',
            'versatility', 'compliment_factor', 'heat_resistance',
            'projection_level', 'longevity_score', 'sillage_score',
            'mass_appeal', 'uniqueness', 'quality_score', 'popularity',
            'complexity'
        ]}
    
    def _log_dataset_stats(self):
        """Log dataset statistics"""
        if not self.perfume_data:
            return
        
        logger.info("=" * 60)
        logger.info("DATASET STATISTICS")
        logger.info("=" * 60)
        
        # Basic counts
        logger.info(f"Total perfumes: {len(self.perfume_data)}")
        
        # Brand distribution
        brands = [p['brand'] for p in self.perfume_data]
        logger.info(f"Unique brands: {len(set(brands))}")
        
        # Gender distribution
        genders = [p['metadata']['gender'] for p in self.perfume_data]
        gender_counts = Counter(genders)
        logger.info(f"Gender distribution: {dict(gender_counts)}")
        
        # Rating statistics
        ratings = [p['metadata']['rating'] for p in self.perfume_data]
        logger.info(f"Average rating: {np.mean(ratings):.3f}")
        logger.info(f"Max rating: {np.max(ratings):.3f}")
        logger.info(f"Min rating: {np.min(ratings):.3f}")
        
        # Tag statistics
        if self.perfume_data and 'custom_tags' in self.perfume_data[0]:
            tag_names = list(self.perfume_data[0]['custom_tags'].keys())
            logger.info(f"\nTag Statistics ({len(tag_names)} tags):")
            for tag in tag_names[:10]:  # Show first 10
                values = [p['custom_tags'][tag] for p in self.perfume_data]
                logger.info(f"  {tag}: mean={np.mean(values):.3f}, std={np.std(values):.3f}")
        
        # Note statistics
        all_notes = []
        for p in self.perfume_data:
            all_notes.extend(p['notes'])
        
        logger.info(f"\nTotal notes: {len(all_notes)}")
        logger.info(f"Unique notes: {len(set(all_notes))}")
        
        # Most common notes
        note_counts = Counter(all_notes)
        top_notes = note_counts.most_common(10)
        logger.info("Top 10 notes:")
        for note, count in top_notes:
            logger.info(f"  {note}: {count}")
        
        logger.info("=" * 60)
    
    def create_embeddings(self, batch_size: int = 32):
        """Create embeddings for all perfumes"""
        logger.info("Creating embeddings...")
        
        if not self.perfume_data:
            raise ValueError("No perfume data loaded. Call load_and_structure_data first.")
        
        embeddings = {}
        
        # Prepare texts for embedding
        texts = []
        perfume_ids = []
        
        for perfume in self.perfume_data:
            # Create comprehensive text for embedding
            text_for_embedding = f"""
            PERFUME: {perfume['name']}
            BRAND: {perfume['brand']}
            NOTES: {', '.join(perfume['notes'])}
            DESCRIPTION: {perfume['description'][:120]}  # First 200 chars
            GENDER: {perfume['metadata']['gender']}
            SEASON: {', '.join(perfume['metadata']['season'])}
            OCCASION: {', '.join(perfume['metadata']['occasion'])}
            RATING: {perfume['metadata']['rating']:.2f}
            TAGS: {json.dumps({k: f'{v:.2f}' for k, v in perfume['custom_tags'].items()})}
            """
            
            texts.append(text_for_embedding)
            perfume_ids.append(perfume['id'])
        
        # Create embeddings in batches
        logger.info(f"Generating embeddings for {len(texts)} perfumes...")
        
        all_embeddings = self.embedding_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # Store embeddings
        for idx, embedding in enumerate(all_embeddings):
            perfume_id = perfume_ids[idx]
            perfume = self.perfume_data[idx]
            
            embeddings[perfume_id] = {
                'embedding': embedding,
                'name': perfume['name'],
                'brand': perfume['brand'],
                'tags': perfume['custom_tags'],
                'metadata': perfume['metadata'],
                'notes': perfume['notes']
            }
        
        logger.info(f"Created embeddings for {len(embeddings)} perfumes")
        return embeddings
    
    def create_tfidf_features(self):
        """Create TF-IDF features"""
        logger.info("Creating TF-IDF features...")
        
        if not self.perfume_data:
            raise ValueError("No perfume data loaded. Call load_and_structure_data first.")
        
        documents = []
        perfume_ids = []
        
        for perfume in self.perfume_data:
            # Combine all text information
            doc_parts = [
                perfume['name'],
                perfume['brand'],
                ' '.join(perfume['notes']),
                perfume['description'][:500],  # First 500 chars
                perfume['metadata']['gender'],
                ' '.join(perfume['metadata']['season']),
                ' '.join(perfume['metadata']['occasion'])
            ]
            
            doc = ' '.join([str(part) for part in doc_parts])
            documents.append(doc)
            perfume_ids.append(perfume['id'])
        
        # Create TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.9,
            sublinear_tf=True  # Use 1 + log(tf)
        )
        
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)
        logger.info(f"Created TF-IDF matrix: {tfidf_matrix.shape}")
        
        return tfidf_matrix, perfume_ids
    
    def save_data(self, base_path: str):
        """Save all processed data"""
        logger.info(f"Saving data to {base_path}")
        
        if not self.perfume_data:
            raise ValueError("No data to save. Process data first.")
        
        # Create directory if it doesn't exist
        os.makedirs(base_path, exist_ok=True)
        
        # Save perfume data
        data_path = os.path.join(base_path, "perfume_data.pkl")
        with open(data_path, 'wb') as f:
            pickle.dump({
                'perfume_data': self.perfume_data,
                'tfidf_vectorizer': self.tfidf_vectorizer,
                'timestamp': datetime.now().isoformat()
            }, f)
        
        # Create and save embeddings
        embeddings = self.create_embeddings()
        embeddings_path = os.path.join(base_path, "perfume_embeddings.pkl")
        with open(embeddings_path, 'wb') as f:
            pickle.dump(embeddings, f)
        
        # Create and save TF-IDF features
        tfidf_matrix, perfume_ids = self.create_tfidf_features()
        tfidf_path = os.path.join(base_path, "tfidf_features.pkl")
        with open(tfidf_path, 'wb') as f:
            pickle.dump({
                'matrix': tfidf_matrix,
                'perfume_ids': perfume_ids,
                'feature_names': self.tfidf_vectorizer.get_feature_names_out()
            }, f)
        
        # Save metadata summary
        summary_path = os.path.join(base_path, "dataset_summary.json")
        summary = {
            'total_perfumes': len(self.perfume_data),
            'unique_brands': len(set([p['brand'] for p in self.perfume_data])),
            'timestamp': datetime.now().isoformat(),
            'columns_used': list(self.df.columns) if self.df is not None else []
        }
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"✅ Data saved successfully to {base_path}")
        logger.info(f"  - Perfume data: {data_path}")
        logger.info(f"  - Embeddings: {embeddings_path}")
        logger.info(f"  - TF-IDF features: {tfidf_path}")
        logger.info(f"  - Summary: {summary_path}")
        
        return {
            'perfume_data_path': data_path,
            'embeddings_path': embeddings_path,
            'tfidf_path': tfidf_path,
            'summary_path': summary_path
        }
    
    def load_saved_data(self, base_path: str):
        """Load previously saved data"""
        logger.info(f"Loading data from {base_path}")
        
        data_path = os.path.join(base_path, "perfume_data.pkl")
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        
        self.perfume_data = data['perfume_data']
        self.tfidf_vectorizer = data['tfidf_vectorizer']
        
        logger.info(f"Loaded {len(self.perfume_data)} perfumes")
        return self.perfume_data

# Helper function to run the pipeline
def run_pipeline():
    """Run the complete data pipeline"""
    print("🚀 Starting ScentHunt Data Pipeline")
    print("=" * 50)
    
    # Initialize processor
    processor = FragranceDataProcessor()
    
    # Paths - CHANGE THESE TO YOUR ACTUAL PATHS
    csv_path = "E:/Arhum Data/New folder/data/merged_perfumes_preprocessed.csv"
    save_base_path = "E:/p1/processed_data"
    
    # Create directory if it doesn't exist
    if not os.path.exists(save_base_path):
        os.makedirs(save_base_path)
        print(f"📁 Created directory: {save_base_path}")
    
    try:
        # Step 1: Load and structure data
        print("📥 Step 1: Loading and structuring data...")
        perfume_data = processor.load_and_structure_data(csv_path)
        
        # Step 2: Save all data
        print("\n💾 Step 2: Saving processed data...")
        saved_paths = processor.save_data(save_base_path)
        
        print("\n" + "=" * 50)
        print("✅ Processing complete!")
        print("=" * 50)
        print(f"📊 Total perfumes processed: {len(perfume_data)}")
        print(f"💾 Data saved to: {save_base_path}")
        
        # Show sample
        if perfume_data:
            print("\n📋 Sample perfume (first in dataset):")
            sample = perfume_data[0]
            print(f"  Name: {sample['name']}")
            print(f"  Brand: {sample['brand']}")
            print(f"  Notes: {', '.join(sample['notes'][:3])}...")
            print(f"  Gender: {sample['metadata']['gender']}")
            print(f"  Rating: {sample['metadata']['rating']:.2f}")
            print(f"  Seasons: {', '.join(sample['metadata']['season'])}")
            print(f"  Top 5 tags:")
            for i, (tag, value) in enumerate(list(sample['custom_tags'].items())[:5]):
                print(f"    {tag}: {value:.3f}")
        
        return saved_paths
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

# Main execution
if __name__ == "__main__":
    # Run the pipeline
    saved_paths = run_pipeline()
    
    if saved_paths:
        print("\n Pipeline completed successfully!")
        print(" Files created:")
        for key, path in saved_paths.items():
            file_size = os.path.getsize(path) / (1024*1024)  # MB
            print(f"  • {key}: {os.path.basename(path)} ({file_size:.2f} MB)")
        
        print("\n Next step: Run 'python test_pipeline.py' to verify the data.")