# 🌸 ScentHunt AI - Client User Guide

Welcome to **ScentHunt AI**, your intelligent perfume recommendation system. This guide will help you set up and run the application on your local machine.

## 📦 Package Contents
Ensure you have the following files/folders in your directory:
- `api/` - Backend API server
- `app/` - Frontend User Interface
- `data/` - Database and Model files
- `requirements.txt` - List of dependencies
- `run_recommendation.py` - Quick command-line tool
- `config.py` - Configuration settings

---

## 🚀 Installation

### 1. Install Python
Ensure you have **Python 3.8 or higher** installed.
- [Download Python](https://www.python.org/downloads/)

### 2. Set Up Virtual Environment (Recommended)
Open your terminal (Command Prompt or PowerShell) in this folder and run:

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Once the virtual environment is valid (you'll see `(venv)` in your prompt), install the required libraries:
```bash
pip install -r requirements.txt
```
*Note: This may take a few minutes as it downloads the AI models.*

---

## 🖥️ Running the Application

To use the full visual interface, you need to run two components: the **Backend API** and the **Frontend App**.

### Step 1: Start the Backend API
Open a terminal, activate your environment, and run:
```bash
cd api
uvicorn main:app --reload
```
*Keep this terminal open. The API is now running at `http://127.0.0.1:8000`.*

### Step 2: Start the Frontend App
Open a **new** terminal window, activate your environment again, and run:
```bash
streamlit run app/streamlit_app.py
```
*This will automatically open your web browser to `http://localhost:8501`.*

**🎉 You are now ready to use ScentHunt AI!**

---

## ⚡ Quick CLI Mode
If you want a quick recommendation without the web interface:
```bash
python run_recommendation.py
```
Follow the on-screen prompts to get instant perfume suggestions.

---

## ❓ Troubleshooting

**Issue: "Module not found" error**
- Ensure you activated the virtual environment (`venv\Scripts\activate`) before running commands.
- detailed: Run `pip install -r requirements.txt` again to check for missing packages.

**Issue: "API is not running" in the App**
- Make sure the terminal running `uvicorn main:app` is still open and hasn't shown any errors.
- Ensure you started the API *before* the Streamlit app.

**Issue: Model download fails**
- Check your internet connection. The first run requires downloading the Sentence Transformer model (approx. 100-200MB).
