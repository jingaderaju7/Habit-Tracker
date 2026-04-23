"""
Habit Tracker - Flask Web Application
Main application with routes for the dashboard and API endpoints.
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for
from datetime import datetime, timedelta
import os

# Use absolute paths so Flask finds templates/static regardless of where you run the script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
STATIC_DIR = os.path.join(BASE_DIR, 'static')

# Add BASE_DIR to sys.path so imports work from any directory
import sys
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from models import HabitManager
from ml_engine import HabitPredictor, InsightGenerator

app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)
app.secret_key = 'habit-tracker-secret-key-2024'

manager = HabitManager()
predictor = HabitPredictor()
insight_gen = InsightGenerator()


# ---- Page Routes ----

@app.route('/')
def index():
    """Main dashboard page."""
    habits = manager.get_all_habits()
    # Convert Habit objects to dicts for JSON serialization in templates
    habits_json = [h.to_dict() for h in habits]
    today = datetime.now().strftime('%Y-%m-%d')
    
    habit_data = []
    for habit in habits:
        stats = manager.get_habit_stats(habit.id)
        habit_data.append({
            **stats,
            "is_completed_today": manager.is_completed(habit.id, today)
        })
    
    # All habits heatmap
    all_heatmap = manager.get_all_heatmap_data(days=365)
    
    # ML predictions for each habit
    ml_results = {}
    for habit in habits:
        training_data = manager.get_ml_training_data(habit.id, days=180)
        training_result = predictor.train(habit.id, training_data['features'],
                                           training_data['labels'])
        
        # Today's prediction
        today_features = predictor.get_feature_vector_for_date(
            manager.completions.get(habit.id, set()), today, habit.created_at
        )
        today_pred = predictor.predict(habit.id, today_features)
        
        # Next week prediction
        next_week_features = []
        for d in range(7):
            future_date = (datetime.now().date() + timedelta(days=d+1)).isoformat()
            feat = predictor.get_feature_vector_for_date(
                manager.completions.get(habit.id, set()), future_date, habit.created_at
            )
            next_week_features.append(feat)
        
        week_pred = predictor.predict_week(habit.id, next_week_features)
        
        # Insights
        insights = insight_gen.generate_insights(training_result, week_pred, stats)
        
        ml_results[habit.id] = {
            "training": training_result,
            "today": today_pred,
            "week": week_pred,
            "insights": insights
        }
    
    return render_template('index.html',
                          habits=habits_json,
                          habit_data=habit_data,
                          today=today,
                          all_heatmap=all_heatmap,
                          ml_results=ml_results)


# ---- API Routes ----

@app.route('/api/habits', methods=['POST'])
def add_habit():
    """Add a new habit."""
    data = request.get_json()
    name = data.get('name', '').strip()
    category = data.get('category', 'General')
    color = data.get('color', '#4CAF50')
    
    if not name:
        return jsonify({"error": "Habit name is required"}), 400
    
    habit = manager.add_habit(name, category, color)
    return jsonify({"success": True, "habit": habit.to_dict()})


@app.route('/api/habits/<habit_id>', methods=['DELETE'])
def delete_habit(habit_id):
    """Delete a habit."""
    success = manager.delete_habit(habit_id)
    if success:
        return jsonify({"success": True})
    return jsonify({"error": "Habit not found"}), 404


@app.route('/api/toggle', methods=['POST'])
def toggle_completion():
    """Toggle daily completion for a habit."""
    data = request.get_json()
    habit_id = data.get('habit_id')
    date_str = data.get('date', datetime.now().strftime('%Y-%m-%d'))
    
    if not habit_id:
        return jsonify({"error": "Habit ID is required"}), 400
    
    completed = manager.toggle_completion(habit_id, date_str)
    return jsonify({
        "success": True,
        "completed": completed,
        "streak": manager.get_streak(habit_id)
    })


@app.route('/api/habits/<habit_id>/heatmap')
def get_heatmap(habit_id):
    """Get heatmap data for a habit."""
    days = request.args.get('days', 365, type=int)
    data = manager.get_heatmap_data(habit_id, days)
    return jsonify(data)


@app.route('/api/habits/<habit_id>/weekly')
def get_weekly(habit_id):
    """Get weekly progress data for a habit."""
    weeks = request.args.get('weeks', 8, type=int)
    data = manager.get_weekly_data(habit_id, weeks)
    return jsonify(data)


@app.route('/api/habits/<habit_id>/stats')
def get_stats(habit_id):
    """Get detailed stats for a habit."""
    stats = manager.get_habit_stats(habit_id)
    return jsonify(stats)


@app.route('/api/habits/<habit_id>/predict')
def get_prediction(habit_id):
    """Get ML prediction for a habit."""
    # Train/retrain the model
    training_data = manager.get_ml_training_data(habit_id, days=180)
    training_result = predictor.train(habit_id, training_data['features'],
                                       training_data['labels'])
    
    # Today's prediction
    today = datetime.now().strftime('%Y-%m-%d')
    today_features = predictor.get_feature_vector_for_date(
        manager.completions.get(habit_id, set()), today
    )
    today_pred = predictor.predict(habit_id, today_features)
    
    return jsonify({
        "training": training_result,
        "prediction": today_pred
    })


@app.route('/api/habits/<habit_id>/predict/week')
def get_week_prediction(habit_id):
    """Get 7-day ML prediction for a habit."""
    next_week_features = []
    for d in range(7):
        future_date = (datetime.now().date() + timedelta(days=d+1)).isoformat()
        feat = predictor.get_feature_vector_for_date(
            manager.completions.get(habit_id, set()), future_date
        )
        next_week_features.append(feat)
    
    week_pred = predictor.predict_week(habit_id, next_week_features)
    return jsonify(week_pred)


@app.route('/api/habits/<habit_id>/insights')
def get_insights(habit_id):
    """Get ML-generated insights for a habit."""
    training_data = manager.get_ml_training_data(habit_id, days=180)
    training_result = predictor.train(habit_id, training_data['features'],
                                       training_data['labels'])
    
    next_week_features = []
    for d in range(7):
        future_date = (datetime.now().date() + timedelta(days=d+1)).isoformat()
        feat = predictor.get_feature_vector_for_date(
            manager.completions.get(habit_id, set()), future_date
        )
        next_week_features.append(feat)
    
    week_pred = predictor.predict_week(habit_id, next_week_features)
    stats = manager.get_habit_stats(habit_id)
    insights = insight_gen.generate_insights(training_result, week_pred, stats)
    
    return jsonify({"insights": insights})


# ---- Utility Routes ----

@app.route('/api/sample-data')
def generate_sample_data():
    """Generate sample habit data for demonstration."""
    from sample_data import generate_sample_habits
    result = generate_sample_habits(manager)
    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
