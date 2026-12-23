# AI-Based Sentiment Analyzer

An AI-powered web application that analyzes social media posts and product reviews to classify user sentiment into **Positive**, **Negative**, or **Neutral**, stores the results in **MongoDB**, and generates visual reports.

## Tech Stack
- **Backend:** Python, Flask
- **AI / NLP:** Hugging Face Transformers (`cardiffnlp/twitter-roberta-base-sentiment-latest`), PyTorch
- **Database:** MongoDB (`pymongo`)
- **Visualization:** Chart.js

## Features
- Single-file Flask application with embedded dashboard
- Real-time sentiment classification with confidence scores
- Persistent storage of analyzed reviews in MongoDB
- Visualized sentiment distribution report (Doughnut Chart)
- REST API endpoint (`/api/stats`) for sentiment metrics

## Setup & Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start MongoDB:**
   Ensure MongoDB is running locally on `mongodb://localhost:27017/`, or set your MongoDB Atlas connection string:
   ```bash
   export MONGO_URI="your_mongodb_connection_string"
   ```

3. **Run the application:**
   ```bash
   python sentiment_analyzer.py
   ```

4. Open `http://127.0.0.1:5000` in your browser.
