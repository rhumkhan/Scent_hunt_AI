
### **2. documentation/QUICK_START.md**
```markdown
# ⚡ Quick Start Guide (5 Minutes)

## Step 1: Install
```bash
# Clone or extract the package
unzip ScentHunt_AI_Package.zip
cd ScentHunt_AI_Package

# Create virtual environment
python -m venv venv
# On Windows: venv\Scripts\activate
# On Mac/Linux: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
#step:02
# Place your CSV data in: data/raw/merged_perfumes_preprocessed.csv
# Run data processing (optional - if you have raw data)
python code/data_pipeline.py
#step:03
cd api
uvicorn main:app --reload --host 0.0.0.0 --port 8000