## ScentHunt AI - Perfume Recommendation System

**ScentHunt AI** is an intelligent fragrance recommendation engine that uses a hybrid approach of semantic search (embeddings) and keyword matching (TF-IDF) to find the perfect perfume for any occasion, season, or preference.

## 🚀 Usage Guide

This project offers two ways to interact with the recommendation system:
1. **Interactive User Script**: A simple command-line interface for quick recommendations.
2. **API Server**: A full-featured REST API for developers and integration.

---

### 📦 Installation

Prerequisites:
- Python 3.8+
- pip (Python package manager)

1. **Clone or Download** the project repository.
2. **Navigate** to the project directory:
   ```bash
   cd path/to/ScentHunt_AI
   ```
3. **Create a Virtual Environment** (Recommended):
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # Mac/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```
4. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: This may take a few minutes as it downloads machine learning models.*

---

### 🏃‍♂️ Quick Start (User Script)

For a simple, interactive experience without setting up a server:

1. Run the recommendation script:
   ```bash
   python run_recommendation.py
   ```
2. Enter your query when prompted. Examples:
   - "fresh summer citrus scent for office"
   - "romantic date night perfume for women"
   - "woody and spicy winter fragrance"
3. View the top recommendations with similarity scores and notes.
4. Type `exit` or `quit` to stop the script.

---

### 🛠️ Developer Guide (API Server)

To run the full backend server for integration:

1. **Start the API Server**:
   ```bash
   cd api
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```
   *Note: Ensure you are in the `api` directory before running this command.*

2. **Access the API**:
   - **Swagger UI (Docs)**: [http://localhost:8000/docs](http://localhost:8000/docs)
   - **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

3. **API Endpoints**:
   - `POST /api/recommend`: Get recommendations.
   - `GET /api/perfume/{id}`: Get details for a specific perfume.
   - `POST /api/similar`: Find perfumes similar to another.
   - `GET /api/search`: Advanced search with specific filters.

#### Example Integration (Python)

```python
import requests

url = "http://localhost:8000/api/recommend"
payload = {
    "query": "fresh summer citrus",
    "limit": 5,
    "method": "hybrid"
}
headers = {"Content-Type": "application/json"}

response = requests.post(url, json=payload, headers=headers)
print(response.json())
```

#### Example Integration (cURL)

```bash
curl -X POST "http://localhost:8000/api/recommend" \
     -H "Content-Type: application/json" \
     -d '{"query": "fresh summer citrus", "limit": 5}'
```

---

## 📂 Project Structure

- `data/`: Contains processed perfume data and embeddings.
- `fragrance_model.py`: Core logic for the specific recommender system.
- `api/main.py`: FastAPI application defining endpoints.
- `run_recommendation.py`: Simple User interaction script.
- `requirements.txt`: Python dependencies.