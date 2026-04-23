# 🎯 Habit Tracker - AI-Powered Mini Project

A complete **Habit Tracker** web application built with **Python (Flask)**, **HTML/CSS/JavaScript**, and **Machine Learning (scikit-learn)**. Track daily habits with streaks, GitHub-style heatmaps, weekly progress charts, and AI-powered predictions.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-3.1-green?logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange?logo=scikit-learn)
![HTML](https://img.shields.io/badge/HTML5-E34F26?logo=html5)
![CSS](https://img.shields.io/badge/CSS3-1572B6?logo=css3)

---

## Features

### Core Functionality
- **Add/Delete Habits** — Create habits with custom name, category, and color
- **Daily Check-in Toggle** — Click to mark habits as completed for any day
- **Streak Counter** — Current streak badge with 🔥 fire animation for 7+ day streaks
- **Longest Streak Tracking** — Historical best streak displayed per habit
- **30-Day Completion Rate** — Quick glance at recent consistency

### Visual Dashboard
- **GitHub-Style Heatmap** — 365-day activity calendar with 5 intensity levels, hover tooltips
- **Weekly Bar Chart** — 8-week progress bars showing completions per week
- **Dark Theme UI** — Modern GitHub-inspired dark design with smooth animations
- **Responsive Layout** — Works on desktop and mobile devices

### Machine Learning (AI)
- **Algorithm**: Gradient Boosting Classifier (sklearn.ensemble)
- **Today's Prediction**: Probability of completing each habit today
- **7-Day Forecast**: Day-by-day completion probability for the upcoming week
- **Feature Importance**: Visual breakdown of what drives your habits (day-of-week, streak momentum, etc.)
- **Personalized Insights**: AI-generated tips based on your patterns
- **Model Training**: Automatically trains on 180 days of your completion history

### ML Features (Dataset)
The model uses 8 engineered features from your habit history:
| Feature | Description |
|---------|-------------|
| `day_of_week` | Monday=0 to Sunday=6 |
| `day_of_month` | Calendar day (1-31) |
| `month` | Month of year (1-12) |
| `is_weekend` | Binary: 1 for Sat/Sun |
| `last_1_day` | Completed yesterday? (0/1) |
| `last_3_days` | Completions in past 3 days |
| `last_7_days` | Completions in past 7 days |
| `current_streak` | Consecutive days completed |

---

## Project Structure

```
habit-tracker/
├── app.py                  # Flask web application & API routes
├── models.py               # Data models, CRUD, streak & analytics logic
├── ml_engine.py            # ML prediction engine (Gradient Boosting)
├── sample_data.py          # Generates realistic demo data (120 days)
├── requirements.txt        # Python dependencies
├── data/                   # JSON-based data storage (auto-created)
│   ├── habits.json         # Habit definitions
│   ├── completions.json    # Daily completion records
│   └── ml_models/          # Trained ML models (.joblib)
└── templates/
    └── index.html          # Complete dashboard (HTML + CSS + JS)
```

---

## How to Run

### 1. Install Dependencies

```bash
pip install flask numpy scikit-learn joblib python-dateutil
```

### 2. Run the Application

```bash
cd habit-tracker
python app.py
```

### 3. Open in Browser

Navigate to: **http://localhost:5000**

### 4. Get Started
- Click **"Generate Sample Data (Demo)"** to populate 5 habits with 120 days of history
- Or add your own habits manually with the form

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/habits` | Add a new habit |
| `DELETE` | `/api/habits/<id>` | Delete a habit |
| `POST` | `/api/toggle` | Toggle daily completion |
| `GET` | `/api/habits/<id>/heatmap` | Heatmap data (365 days) |
| `GET` | `/api/habits/<id>/weekly` | Weekly progress (8 weeks) |
| `GET` | `/api/habits/<id>/stats` | Detailed statistics |
| `GET` | `/api/habits/<id>/predict` | ML prediction for today |
| `GET` | `/api/habits/<id>/predict/week` | 7-day ML forecast |
| `GET` | `/api/habits/<id>/insights` | AI-generated insights |
| `GET` | `/api/sample-data` | Generate demo data |

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| **Python 3.12** | Core programming language |
| **Flask 3.1** | Web framework & REST API |
| **scikit-learn 1.5** | ML model (Gradient Boosting Classifier) |
| **NumPy** | Numerical operations for ML features |
| **HTML5/CSS3** | Dashboard UI with dark theme |
| **JavaScript** | Interactivity, charts, AJAX calls |
| **JSON** | Lightweight data storage (no database needed) |
