import os
from datetime import datetime, timezone
from flask import Flask, render_template_string, request, jsonify
from pymongo import MongoClient
from transformers import pipeline

app = Flask(__name__)

MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
client = MongoClient(MONGO_URI)
db = client["sentiment_db"]
collection = db["reviews"]

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI-Based Sentiment Analyzer</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { font-family: Arial, sans-serif; background: #f4f6f9; margin: 0; padding: 30px; color: #333; }
        .container { max-width: 900px; margin: auto; background: #fff; padding: 25px; border-radius: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
        h1, h2 { color: #1e293b; }
        textarea { width: 100%; height: 100px; padding: 12px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 15px; box-sizing: border-box; }
        button { margin-top: 10px; padding: 10px 20px; background: #2563eb; color: #fff; border: none; border-radius: 6px; font-size: 15px; cursor: pointer; }
        button:hover { background: #1d4ed8; }
        .result-box { margin-top: 20px; padding: 15px; border-radius: 6px; background: #eff6ff; border-left: 5px solid #2563eb; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; margin-top: 30px; align-items: start; }
        .chart-container { max-width: 320px; margin: auto; }
        table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }
        th, td { padding: 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }
        .badge { padding: 4px 8px; border-radius: 4px; color: #fff; font-weight: bold; text-transform: capitalize; font-size: 12px; }
        .positive { background: #16a34a; }
        .negative { background: #dc2626; }
        .neutral { background: #64748b; }
    </style>
</head>
<body>
    <div class="container">
        <h1>AI-Based Sentiment Analyzer</h1>
        <form method="POST">
            <textarea name="review_text" placeholder="Enter a product review or social media post..." required></textarea>
            <button type="submit">Analyze Sentiment</button>
        </form>

        {% if latest_result %}
        <div class="result-box">
            <strong>Result:</strong>
            <span class="badge {{ latest_result.sentiment }}">{{ latest_result.sentiment }}</span>
            ({{ latest_result.score }}% confidence)
            <p style="margin: 8px 0 0;">"{{ latest_result.text }}"</p>
        </div>
        {% endif %}

        <div class="grid">
            <div>
                <h2>Sentiment Report</h2>
                <div class="chart-container">
                    <canvas id="sentimentChart"></canvas>
                </div>
            </div>
            <div>
                <h2>Recent Analyses</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Review</th>
                            <th>Sentiment</th>
                            <th>Score</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for item in recent_reviews %}
                        <tr>
                            <td>{{ item.text[:60] }}{% if item.text|length > 60 %}...{% endif %}</td>
                            <td><span class="badge {{ item.sentiment }}">{{ item.sentiment }}</span></td>
                            <td>{{ item.score }}%</td>
                        </tr>
                        {% else %}
                        <tr>
                            <td colspan="3">No reviews analyzed yet.</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        const stats = {{ stats | tojson }};
        const ctx = document.getElementById("sentimentChart").getContext("2d");
        new Chart(ctx, {
            type: "doughnut",
            data: {
                labels: ["Positive", "Negative", "Neutral"],
                datasets: [{
                    data: [stats.positive, stats.negative, stats.neutral],
                    backgroundColor: ["#16a34a", "#dc2626", "#64748b"]
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: { position: "bottom" }
                }
            }
        });
    </script>
</body>
</html>
"""


def get_sentiment_stats():
    pipeline_agg = [
        {"$group": {"_id": "$sentiment", "count": {"$sum": 1}}}
    ]
    results = list(collection.aggregate(pipeline_agg))
    stats = {"positive": 0, "negative": 0, "neutral": 0}
    for item in results:
        label = item["_id"].lower()
        if label in stats:
            stats[label] = item["count"]
    return stats


@app.route("/", methods=["GET", "POST"])
def index():
    latest_result = None
    if request.method == "POST":
        text = request.form.get("review_text", "").strip()
        if text:
            prediction = sentiment_pipeline(text[:512])[0]
            sentiment = prediction["label"].lower()
            score = round(prediction["score"] * 100, 2)

            record = {
                "text": text,
                "sentiment": sentiment,
                "score": score,
                "timestamp": datetime.now(timezone.utc)
            }
            collection.insert_one(record)
            latest_result = record

    recent_reviews = list(collection.find().sort("timestamp", -1).limit(10))
    stats = get_sentiment_stats()
    return render_template_string(
        HTML_TEMPLATE,
        latest_result=latest_result,
        recent_reviews=recent_reviews,
        stats=stats
    )


@app.route("/api/stats", methods=["GET"])
def api_stats():
    return jsonify(get_sentiment_stats())


if __name__ == "__main__":
    app.run(debug=True)
