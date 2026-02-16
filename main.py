# File: api/main.py
from fastapi import FastAPI, HTTPException, Query, Request, status, Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Dict, List, Any
from contextlib import asynccontextmanager
from urllib3 import request
import uvicorn
from datetime import datetime
import logging
import sys
import os
from functools import lru_cache
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fragrance_model import HybridRecommender

# ===========================
# Logging Configuration
# ===========================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ===========================
# Configuration
# ===========================
class Settings:
    """Application settings"""
    APP_NAME = "your-aap-name"
    VERSION = "1.0.1"
    API_PREFIX = "/api"
    
    # Security
    ALLOWED_ORIGINS = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        # Add your production domains here
        # "https://yourdomain.com"
    ]
    
    # Rate limiting
    MAX_REQUESTS_PER_MINUTE = 60
    
    # Data paths
    DATA_PATH = "data/processed_data/perfume_data.pkl"
    EMBEDDINGS_PATH = "data/processed_data/perfume_embeddings.pkl"
    NOTES_EMBEDDINGS_PATH = "data/processed_data/notes_embeddings.pkl"
    TFIDF_PATH = "data/processed_data/tfidf_features.pkl"
    
    # Defaults
    DEFAULT_LIMIT = 10
    MAX_LIMIT = 100
    MIN_LIMIT = 1

settings = Settings()

# ===========================
# Global State
# ===========================
recommender: Optional[HybridRecommender] = None

# ===========================
# Lifespan Context Manager
# ===========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    global recommender
    
    # Startup
    logger.info(f"Starting {settings.APP_NAME}...")
    
    try:
        recommender = HybridRecommender()
        
        success = recommender.load_data(
            settings.DATA_PATH,
            settings.EMBEDDINGS_PATH,
            settings.TFIDF_PATH,
            settings.NOTES_EMBEDDINGS_PATH
        )
        
        if success:
            logger.info("✅ Recommender system initialized successfully")
            
            # Log system stats
            if hasattr(recommender, 'perfume_data') and recommender.perfume_data:
                perfume_count = len(recommender.perfume_data)
                logger.info(f"📊 Loaded {perfume_count} perfumes")
        else:
            logger.error("❌ Failed to initialize recommender system")
            raise RuntimeError("Recommender initialization failed")
            
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}", exc_info=True)
        raise
    
    yield
    
    # Shutdown
    logger.info(f"Shutting down {settings.APP_NAME}...")

# ===========================
# FastAPI App Initialization
# ===========================
app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered fragrance recommendation system with semantic search and hybrid filtering",
    version=settings.VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# ===========================
# CORS Middleware
# ===========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# ===========================
# Request Logging Middleware
# ===========================
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests"""
    start_time = time.time()
    
    # Process request
    response = await call_next(request)
    
    # Calculate processing time
    process_time = time.time() - start_time
    
    # Log request details
    logger.info(
        f"{request.method} {request.url.path} - "
        f"Status: {response.status_code} - "
        f"Time: {process_time:.2f}s"
    )
    
    # Add custom header
    response.headers["X-Process-Time"] = str(process_time)
    
    return response

# ===========================
# Exception Handlers
# ===========================
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "timestamp": datetime.utcnow().isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions"""
    logger.error(f"Unexpected error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "An unexpected error occurred",
            "detail": "Please try again later or contact support if the issue persists",
            "timestamp": datetime.utcnow().isoformat()
        }
    )

# ===========================
# Pydantic Models
# ===========================
class RecommendationRequest(BaseModel):
    """Request model for perfume recommendations"""
    query: str = Field(..., min_length=1, max_length=500, description="Search query")
    filters: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Optional filters")
    limit: Optional[int] = Field(
        default=settings.DEFAULT_LIMIT, 
        ge=settings.MIN_LIMIT, 
        le=settings.MAX_LIMIT,
        description="Number of results to return"
    )
    method: Optional[str] = Field(
        default="hybrid",
        description="Search method: 'embedding', 'tfidf', or 'hybrid'"
    )
    
    @field_validator('method')
    @classmethod
    def validate_method(cls, v):
        allowed_methods = ['embedding', 'tfidf', 'hybrid']
        if v.lower() not in allowed_methods:
            raise ValueError(f"Method must be one of {allowed_methods}")
        return v.lower()
    
    @field_validator('query')
    @classmethod
    def validate_query(cls, v):
        if not v.strip():
            raise ValueError("Query cannot be empty or whitespace only")
        return v.strip()

class SimilarRequest(BaseModel):
    """Request model for finding similar perfumes"""
    perfume_id: int = Field(..., gt=0, description="ID of the perfume")
    limit: Optional[int] = Field(
        default=settings.DEFAULT_LIMIT,
        ge=settings.MIN_LIMIT,
        le=settings.MAX_LIMIT,
        description="Number of similar perfumes to return"
    )

#class ChatRequest(BaseModel):
    """Request model for chat-based recommendations"""
    message: str = Field(..., min_length=1, max_length=1000, description="User message")
    
    @field_validator('message')
    @classmethod
    def validate_message(cls, v):
        if not v.strip():
            raise ValueError("Message cannot be empty")
        return v.strip()

class RecommendationResponse(BaseModel):
    """Response model for recommendations"""
    query: str
    method: str
    count: int
    recommendations: List[Dict[str, Any]]
    timestamp: str

class ErrorResponse(BaseModel):
    """Standard error response"""
    error: str
    detail: Optional[str] = None
    timestamp: str

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    service: str
    components: Dict[str, str]

# ===========================
# Helper Functions
# ===========================
def validate_recommender():
    """Check if recommender is initialized"""
    if not recommender:
        logger.error("Recommender not initialized")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation service is not available. Please try again later."
        )

def build_filters(filters: Dict[str, Any]) -> Dict[str, Any]:
    """
    Standardize and validate filters across all endpoints
    
    Args:
        filters: Raw filters from request
        
    Returns:
        Validated and standardized filters
    """
    if not filters:
        return {}
    
    valid_filters = {}
    allowed_keys = {
        "freshness", "spiciness", "sweetness", "longevity", 
        "compliment_factor", "season", "gender", "projection"
    }
    
    for key, value in filters.items():
        if key in allowed_keys:
            valid_filters[key] = value
    
    return valid_filters

#def extract_chat_intent(text: str) -> Dict[str, Any]:
    """
    Extract search filters from natural language with fallback to no filters
    
    Args:
        text: User's natural language query
        
    Returns:
        Dictionary of extracted filters
    """
    text_lower = text.lower()
    filters = {}
    
    # Season detection
    if "summer" in text_lower:
        filters["season"] = "summer"
    elif "winter" in text_lower:
        filters["season"] = "winter"
    elif "spring" in text_lower:
        filters["season"] = "spring"
    elif "fall" in text_lower or "autumn" in text_lower:
        filters["season"] = "fall"
    
    # Occasion detection - MADE MORE LENIENT
    if "office" in text_lower or "work" in text_lower:
        filters["projection"] = (0.0, 0.5)  # Increased from 0.4
    elif "party" in text_lower or "night out" in text_lower:
        filters["projection"] = (0.5, 1.0)  # Decreased from 0.6
    
    # Longevity detection - MADE MORE LENIENT
    if any(word in text_lower for word in ["long lasting", "all day", "lasting"]):
        filters["longevity"] = (0.5, 1.0)  # Decreased from 0.6
    
    # Scent profile detection - MADE MORE LENIENT
    if "sweet" in text_lower:
        filters["sweetness"] = (0.5, 1.0)  # Decreased from 0.6
    if "fresh" in text_lower:
        filters["freshness"] = (0.5, 1.0)  # Decreased from 0.6
    if "spicy" in text_lower or "spice" in text_lower:
        filters["spiciness"] = (0.5, 1.0)  # Decreased from 0.6
    
    # Gender detection
    if "men" in text_lower or "male" in text_lower:
        filters["gender"] = "male"
    elif "women" in text_lower or "female" in text_lower:
        filters["gender"] = "female"
    elif "unisex" in text_lower:
        filters["gender"] = "unisex"
    
    return filters
def extract_chat_intent(text: str) -> Dict[str, Any]:
    """
    Extract SOFT preferences from natural language.
    These should NEVER fully block results.
    """
    t = text.lower()
    filters = {}

    # ---------- Season (soft) ----------
    for season in ["summer", "winter", "spring", "fall", "autumn"]:
        if season in t:
            filters["season"] = "fall" if season == "autumn" else season
            break

    # ---------- Gender (soft, normalized) ----------
    if any(w in t for w in ["men", "male", "for him"]):
        filters["gender"] = ["male", "men", "for men"]
    elif any(w in t for w in ["women", "female", "for her"]):
        filters["gender"] = ["female", "women", "for women"]
    elif "unisex" in t:
        filters["gender"] = ["unisex", "men and women", "for women and men"]

    # ---------- Occasion / Projection ----------
    if any(w in t for w in ["office", "work", "daily"]):
        filters["projection"] = (0.0, 0.6)
    elif any(w in t for w in ["party", "night", "club"]):
        filters["projection"] = (0.4, 1.0)

    # ---------- Longevity ----------
    if any(w in t for w in ["long lasting", "all day", "strong"]):
        filters["longevity"] = (0.4, 1.0)

    # ---------- Scent profile ----------
    if "fresh" in t:
        filters["freshness"] = (0.4, 1.0)
    if "sweet" in t:
        filters["sweetness"] = (0.4, 1.0)
    if "spicy" in t:
        filters["spiciness"] = (0.4, 1.0)

    return filters

def explain_recommendation(item: Dict[str, Any], query: str) -> str:
    """
    Generate human-readable explanation for recommendation
    
    Args:
        item: Perfume details
        query: Original search query
        
    Returns:
        Explanation string
    """
    reasons = []
    tags = item.get("tags", {})
    query_lower = query.lower()
    
    # Match-based reasons
    if "fresh" in query_lower and tags.get("freshness", 0) > 0.5:
        reasons.append("it has a fresh and clean scent profile")
    
    if any(word in query_lower for word in ["long", "lasting", "all day"]) and tags.get("longevity_score", 0) > 0.5:
        reasons.append("it offers excellent longevity")
    
    if "sweet" in query_lower and tags.get("sweetness", 0) > 0.5:
        reasons.append("it has sweet notes you're looking for")
    
    # General quality indicators
    if tags.get("compliment_factor", 0) > 0.7:
        reasons.append("it's known for getting compliments")
    
    if tags.get("uniqueness", 0) > 0.7:
        reasons.append("it has a unique and distinctive character")
    
    if tags.get("rating", 0) > 4.0:
        reasons.append("it has excellent ratings from users")
    
    # Default reason
    if not reasons:
        reasons.append("it matches your search criteria well")
    
    return "Recommended because " + ", ".join(reasons) + "."

def insights_from_dataset(perfume: dict, user_filters: Dict[str, Any] = None) -> dict:
    """
    Generate perfume insights from dataset and optional user filters.
    """
    if user_filters is None:
        user_filters = {}

    # PERFUME TAGS: accept either key used by your dataset or by the search result
    tags = perfume.get('custom_tags') or perfume.get('tags') or {}
    meta = perfume.get('metadata') or {}

    # 1) best_for_season
    # If user explicitly asked for a season, echo that
    if 'season' in user_filters and user_filters['season']:
        # capitalize (optional) for display
        best_for_season = str(user_filters['season']).capitalize()
    else:
        # else use metadata season list if present
        seasons = meta.get('season')
        if isinstance(seasons, (list, tuple)) and seasons:
            best_for_season = ", ".join(seasons)
        else:
            best_for_season = "All Seasons"

    # 2) best_for_occasion, based on projection level + filters
    proj = tags.get('projection_level', meta.get('projection', 0.5))
    # default
    best_for_occasion = "Versatile"

    # From projection score
    if proj > 0.7:
        best_for_occasion = "Evening/Special Events"
    elif proj < 0.3:
        best_for_occasion = "Office/Daytime"

    # Override if user supplied projection filter range
    if 'projection' in user_filters:
        try:
            proj_min, proj_max = user_filters['projection']
            # if only high projection allowed
            if proj_min >= 0.5:
                best_for_occasion = "Evening/Special Events"
            # if only low projection allowed
            elif proj_max <= 0.5:
                best_for_occasion = "Office/Daytime"
        except Exception:
            pass  # any unexpected structure, ignore

    # 3) strength from projection
    if proj > 0.7:
        strength = "Strong"
    elif proj < 0.3:
        strength = "Light"
    else:
        strength = "Moderate"

    # 4) uniqueness from tag
    uniq = tags.get('uniqueness', 0.5)
    if uniq > 0.8:
        uniqueness = "Very Unique"
    elif uniq > 0.5:
        uniqueness = "Distinctive"
    else:
        uniqueness = "Average"

    return {
        "best_for_season": best_for_season,
        "best_for_occasion": best_for_occasion,
        "strength": strength,
        "uniqueness": uniqueness
    }

def enhance_results(results: List[Dict[str, Any]], user_filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    """
    Add insights and display information to results, using user filters for personalization.
    """
    if user_filters is None:
        user_filters = {}

    enhanced = []

    for result in results:
        try:
            insights = insights_from_dataset(result, user_filters)
        except Exception as e:
            # Log the error for debugging, but don't crash the API
            logger.error(f"Error generating insights for perfume {result.get('id')}: {str(e)}")
            insights = {
                "best_for_season": "Unknown",
                "best_for_occasion": "Unknown",
                "strength": "Unknown",
                "uniqueness": "Unknown"
            }

        # Display similarity
        similarity = result.get('similarity', 0)
        display_similarity = f"{similarity * 100:.1f}% match"

        enhanced_result = {
            **result,
            'insights': insights,
            'display_similarity': display_similarity
        }

        enhanced.append(enhanced_result)

    return enhanced




# ===========================
# Root & Health Endpoints
# ===========================
@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": settings.APP_NAME,
        "version": settings.VERSION,
        "status": "operational",
        "documentation": "/docs",
        "endpoints": {
            "GET /health": "Health check",
            "POST /api/recommend": "Get perfume recommendations",
            "GET /api/perfume/{id}": "Get perfume details",
            "POST /api/similar": "Find similar perfumes",
            "GET /api/search": "Search perfumes with filters",
            "GET /api/stats": "Get system statistics"
        }
    }

@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    is_healthy = recommender is not None
    
    components = {
        "recommender": "initialized" if recommender else "not_initialized",
        "database": "connected" if recommender and recommender.perfume_data else "disconnected"
    }
    
    return {
        "status": "healthy" if is_healthy else "unhealthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": settings.APP_NAME,
        "components": components
    }

# ===========================
# Recommendation Endpoint
# ===========================
@app.post("/api/recommend", response_model=RecommendationResponse, tags=["Recommendations"])
async def get_recommendations(request: RecommendationRequest):
    """
    Get perfume recommendations based on query and filters
    
    Supports three search methods:
    - embedding: Semantic search using embeddings
    - tfidf: Traditional text search
    - hybrid: Combination of both (recommended)
    """
    try:
        validate_recommender()
        
        logger.info(
            f"Recommendation request - Query: '{request.query}', "
            f"Method: {request.method}, Filters: {request.filters}"
        )
        
        # Clean and validate filters
        #valid_filters = build_filters(request.filters)
        filters = {
        **build_filters(request.filters),
        **extract_chat_intent(request.query)
        }

        
        # Execute search based on method
        if request.method == "embedding":
            results = recommender.search_by_embedding(
                request.query,
                request.limit,
                filters
            )
        elif request.method == "tfidf":
            results = recommender.search_by_tfidf(
                request.query,
                request.limit,
                filters
            )
        else:  # hybrid
            results = recommender.hybrid_search(
                request.query,
                request.limit,
                filters
            )
            # 🔁 FALLBACK if filters are too strict
            if not results and filters:
                logger.warning("No results with filters, retrying without filters")
                results = recommender.hybrid_search(
                    request.query,
                    request.limit,
                    {}
                )

        
        # Enhance results with insights
        enhanced_results = enhance_results(results,filters)
        
        logger.info(f"Returned {len(enhanced_results)} recommendations")
        
        return {
            "query": request.query,
            "method": request.method,
            "count": len(enhanced_results),
            "recommendations": enhanced_results,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Recommendation error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate recommendations"
        )

# ===========================
# Perfume Details Endpoint
# ===========================
@app.get("/api/perfume/{perfume_id}", tags=["Perfumes"])
async def get_perfume_details(perfume_id: int = Path(..., gt=0, description="Perfume ID")):
    """
    Get detailed information about a specific perfume
    """
    try:
        validate_recommender()
        
        logger.info(f"Fetching details for perfume ID: {perfume_id}")
        
        details = recommender.get_perfume_details(perfume_id)
        
        if not details:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Perfume with ID {perfume_id} not found"
            )
        
        return {
            "success": True,
            "perfume": details,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching perfume details: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch perfume details"
        )

# ===========================
# Similar Perfumes Endpoint
# ===========================
@app.post("/api/similar", tags=["Recommendations"])
async def find_similar_perfumes(request: SimilarRequest):
    """
    Find perfumes similar to a given perfume
    """
    try:
        validate_recommender()
        
        logger.info(f"Finding similar perfumes for ID: {request.perfume_id}")
        
        similar = recommender.find_similar(request.perfume_id, request.limit)
        
        if not similar:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No similar perfumes found for ID {request.perfume_id}"
            )
        
        return {
            "perfume_id": request.perfume_id,
            "count": len(similar),
            "similar_perfumes": enhance_results(similar),
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error finding similar perfumes: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to find similar perfumes"
        )

# ===========================
# Search Endpoint
# ===========================
@app.get("/api/search", tags=["Search"])
async def search_perfumes(
    q: str = Query(..., min_length=1, max_length=500, description="Search query"),
    method: str = Query("hybrid", description="Search method: hybrid/embedding/tfidf"),
    limit: int = Query(settings.DEFAULT_LIMIT, ge=settings.MIN_LIMIT, le=settings.MAX_LIMIT),
    freshness_min: Optional[float] = Query(None, ge=0.0, le=1.0),
    freshness_max: Optional[float] = Query(None, ge=0.0, le=1.0),
    spiciness_min: Optional[float] = Query(None, ge=0.0, le=1.0),
    spiciness_max: Optional[float] = Query(None, ge=0.0, le=1.0),
    sweetness_min: Optional[float] = Query(None, ge=0.0, le=1.0),
    sweetness_max: Optional[float] = Query(None, ge=0.0, le=1.0),
    longevity_min: Optional[float] = Query(None, ge=0.0, le=1.0),
    longevity_max: Optional[float] = Query(None, ge=0.0, le=1.0),
    gender: Optional[str] = Query(None, description="Gender: male/female/unisex"),
    season: Optional[str] = Query(None, description="Season: summer/winter/spring/fall")
):
    """
    Advanced search with multiple filter options
    """
    try:
        validate_recommender()
        
        # Validate method
        if method.lower() not in ['embedding', 'tfidf', 'hybrid']:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Method must be 'embedding', 'tfidf', or 'hybrid'"
            )
        
        # Build filters
        filters = {}
        
        if freshness_min is not None or freshness_max is not None:
            filters['freshness'] = (
                freshness_min if freshness_min is not None else 0.0,
                freshness_max if freshness_max is not None else 1.0
            )
        
        if spiciness_min is not None or spiciness_max is not None:
            filters['spiciness'] = (
                spiciness_min if spiciness_min is not None else 0.0,
                spiciness_max if spiciness_max is not None else 1.0
            )
        
        if sweetness_min is not None or sweetness_max is not None:
            filters['sweetness'] = (
                sweetness_min if sweetness_min is not None else 0.0,
                sweetness_max if sweetness_max is not None else 1.0
            )
        
        if longevity_min is not None or longevity_max is not None:
            filters['longevity'] = (
                longevity_min if longevity_min is not None else 0.0,
                longevity_max if longevity_max is not None else 1.0
            )
        
        if gender:
            filters['gender'] = gender.lower()
        
        if season:
            filters['season'] = season.lower().replace(" ", "_")
        
        logger.info(f"Search request - Query: '{q}', Method: {method}, Filters: {filters}")
        
        # Perform search
        if method.lower() == "embedding":
            results = recommender.search_by_embedding(q, limit, filters)
        elif method.lower() == "tfidf":
            results = recommender.search_by_tfidf(q, limit, filters)
        else:
            results = recommender.hybrid_search(q, limit, filters)
            if not results and filters:
                logger.warning("Filters too strict, retrying without filters")
                if request.method == "embedding":
                    results = recommender.search_by_embedding(q,limit)
                elif request.method == "tfidf":
                    results = recommender.search_by_tfidf(q,limit)
                else:
                    results = recommender.hybrid_search(q,limit, {})
            
        
        enhanced_results = enhance_results(results, filters)
        
        return {
            "query": q,
            "method": method,
            "filters": filters,
            "count": len(enhanced_results),
            "results": enhanced_results,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Search error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to perform search"
        )

# ===========================
# Statistics Endpoint
# ===========================
@app.get("/api/stats", tags=["General"])
async def get_statistics():
    """
    Get system statistics and dataset information
    """
    try:
        validate_recommender()
        
        # Handle both dict and list structures
        perfumes = (
            recommender.perfume_data.values() 
            if isinstance(recommender.perfume_data, dict) 
            else recommender.perfume_data
        )
        
        total_perfumes = len(perfumes)
        gender_counts = {}
        brand_counts = {}
        ratings = []
        
        for perfume in perfumes:
            metadata = perfume.get('metadata', {})
            
            # Gender distribution
            gender = metadata.get('gender', 'unknown')
            gender_counts[gender] = gender_counts.get(gender, 0) + 1
            
            # Brand distribution (top 10)
            brand = perfume.get('brand', 'Unknown')
            brand_counts[brand] = brand_counts.get(brand, 0) + 1
            
            # Ratings
            rating = metadata.get('rating', 0)
            if rating > 0:
                ratings.append(rating)
        
        # Get top brands
        top_brands = sorted(
            brand_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        avg_rating = sum(ratings) / len(ratings) if ratings else 0
        
        return {
            "total_perfumes": total_perfumes,
            "gender_distribution": gender_counts,
            "average_rating": round(avg_rating, 2),
            "total_ratings": len(ratings),
            "top_brands": dict(top_brands),
            "system": {
                "embeddings_loaded": (
                    len(recommender.embeddings) 
                    if hasattr(recommender, 'embeddings') and recommender.embeddings is not None
                    else 0
                ),
                "faiss_index_size": (
                    recommender.faiss_index.ntotal 
                    if hasattr(recommender, 'faiss_index') and recommender.faiss_index is not None
                    else 0
                ),
                "version": settings.VERSION
            },
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Stats error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch statistics"
        )

# ===========================
# Main Entry Point
# ===========================
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )