🧠 ML Algorithm Recommendation API

An intelligent, explainable Machine Learning advisory system that analyzes a dataset and recommends the most suitable machine learning algorithms, preprocessing steps, evaluation metrics, and even trains a baseline model automatically.

This project is designed as an API-first ML system, similar to internal tools used in real-world ML platforms.

🚀 Key Features

📊 Automatic Dataset Analysis

Detects target column

Identifies problem type (Classification / Regression)

Analyzes missing values

Detects categorical & numerical features

Checks class imbalance

🤖 Algorithm Recommendation Engine

Suggests suitable ML algorithms

Provides clear reasoning for each recommendation

Explainable & rule-based (industry standard)

🧪 Metrics & Preprocessing Suggestions

Recommends evaluation metrics based on dataset

Suggests preprocessing steps (scaling, encoding, etc.)

⚡ Auto Baseline Model Training

Trains a safe baseline model

Returns quick performance metrics

Fast and API-friendly

🌐 Professional Frontend Dashboard

Upload CSV datasets

View API responses in a clean UI

Ideal for demos and recruiters

🛠️ Tech Stack
Backend

Python

FastAPI

Pandas, NumPy

Scikit-learn

Pydantic

Uvicorn

Frontend

HTML

CSS

Vanilla JavaScript

📁 Project Structure
ml_algorithm_recommender_api/
│
├── app/
│   ├── main.py
│   ├── routes/
│   │   └── analyze.py
│   ├── services/
│   │   ├── dataset_analyzer.py
│   │   ├── algorithm_recommender.py
│   │   ├── ml_advisor.py
│   │   └── baseline_trainer.py
│   └── models/
│       └── response_models.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── requirements.txt
└── README.md

⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/your-username/ml_algorithm_recommender_api.git
cd ml_algorithm_recommender_api

2️⃣ Create Virtual Environment
python -m venv venv


Activate it:

Windows

venv\Scripts\activate


Mac / Linux

source venv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt

▶️ Running the Backend API
uvicorn app.main:app --reload


API Base URL:
http://127.0.0.1:8000

Swagger UI:
http://127.0.0.1:8000/docs