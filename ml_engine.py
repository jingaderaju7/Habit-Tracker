"""
Habit Tracker - Machine Learning Engine

Uses Gradient Boosting Classifier to predict habit completion probability
based on temporal patterns, streaks, and day-of-week features.

Algorithm: Gradient Boosting (sklearn.ensemble.GradientBoostingClassifier)
- Chosen for its ability to capture non-linear temporal patterns
- Works well with small-to-medium datasets (180 days of history)
- Provides feature importance for interpretability

Dataset: Auto-generated from user's own habit completion history
- Features: day_of_week, day_of_month, month, is_weekend,
            last_1_day, last_3_days, last_7_days, current_streak
- Target: binary (completed=1, not_completed=0)
"""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
import warnings

warnings.filterwarnings('ignore')

ML_DIR = os.path.join(os.path.dirname(__file__), 'data')
MODEL_DIR = os.path.join(ML_DIR, 'ml_models')


class HabitPredictor:
    """ML-based habit completion predictor using Gradient Boosting."""
    
    FEATURE_NAMES = [
        'day_of_week', 'day_of_month', 'month', 'is_weekend',
        'last_1_day', 'last_3_days', 'last_7_days', 'current_streak'
    ]
    
    def __init__(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.models = {}  # {habit_id: model_dict}
        self.scalers = {}
    
    def _model_path(self, habit_id: str) -> str:
        return os.path.join(MODEL_DIR, f"{habit_id}_model.joblib")
    
    def _scaler_path(self, habit_id: str) -> str:
        return os.path.join(MODEL_DIR, f"{habit_id}_scaler.joblib")
    
    def train(self, habit_id: str, features: list, labels: list) -> dict:
        """
        Train a Gradient Boosting model for habit completion prediction.
        
        Args:
            habit_id: Unique identifier for the habit
            features: List of feature vectors (each is a list of 8 numbers)
            labels: List of binary labels (0 or 1)
        
        Returns:
            Training metrics including accuracy, feature importance, and insights
        """
        if len(features) < 14:
            return {
                "status": "insufficient_data",
                "message": "Need at least 14 days of data to train the model.",
                "days_available": len(features)
            }
        
        X = np.array(features, dtype=np.float64)
        y = np.array(labels, dtype=np.int32)
        
        # Check that we have at least 2 distinct classes (0 and 1) for training
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            return {
                "status": "insufficient_variation",
                "message": f"Training data has only {len(unique_classes)} class(es) ({'completed every day' if 1 in unique_classes else 'no completions yet'}). Need both completed and missed days for prediction.",
                "classes_found": unique_classes.tolist(),
                "days_available": len(features)
            }
        
        try:
            return self._train_model(habit_id, X, y)
        except Exception as e:
            return {
                "status": "training_error",
                "message": f"Model training failed: {str(e)}",
                "days_available": len(features)
            }

    def _train_model(self, habit_id: str, X: np.ndarray, y: np.ndarray) -> dict:
        """Internal method that actually trains the model."""
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train Gradient Boosting Classifier
        model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            min_samples_split=5,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42
        )
        
        # Cross-validation with safe fold count
        n_folds = min(5, max(2, len(y) // 7))
        cv_scores = cross_val_score(model, X_scaled, y, cv=n_folds, scoring='accuracy')
        
        # Train on full data
        model.fit(X_scaled, y)
        
        # Save model and scaler
        joblib.dump(model, self._model_path(habit_id))
        joblib.dump(scaler, self._scaler_path(habit_id))
        
        # Feature importance
        importance = dict(zip(self.FEATURE_NAMES, model.feature_importances_.tolist()))
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        
        # Completion rate
        completion_rate = round(y.mean() * 100, 1)
        
        # Predictability score (model confidence)
        predictability = round(float(np.mean(cv_scores)) * 100, 1)
        
        return {
            "status": "trained",
            "algorithm": "Gradient Boosting Classifier",
            "days_trained": len(X),
            "accuracy_cv": round(float(np.mean(cv_scores)), 3),
            "accuracy_std": round(float(np.std(cv_scores)), 3),
            "completion_rate": completion_rate,
            "predictability_score": predictability,
            "feature_importance": sorted_importance,
            "top_predictor": sorted_importance[0][0] if sorted_importance else "N/A",
            "model_complexity": f"n_estimators={100}, max_depth={4}"
        }
    
    def predict(self, habit_id: str, feature_vector: list) -> dict:
        """
        Predict the probability of completing a habit today.
        
        Args:
            habit_id: Unique identifier for the habit
            feature_vector: List of 8 features for the prediction day
        
        Returns:
            Prediction probability and classification
        """
        model_path = self._model_path(habit_id)
        scaler_path = self._scaler_path(habit_id)
        
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            return {
                "status": "no_model",
                "message": "Model not trained yet. Need more data."
            }
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        X = np.array([feature_vector], dtype=np.float64)
        X_scaled = scaler.transform(X)
        
        proba = model.predict_proba(X_scaled)[0]
        predicted_class = int(model.predict(X_scaled)[0])
        
        return {
            "status": "predicted",
            "probability": round(float(proba[1]) * 100, 1),
            "prediction": "likely_complete" if predicted_class == 1 else "likely_skip",
            "confidence": round(float(max(proba)) * 100, 1)
        }
    
    def predict_week(self, habit_id: str, features_list: list) -> dict:
        """Predict completion probability for the next 7 days."""
        model_path = self._model_path(habit_id)
        scaler_path = self._scaler_path(habit_id)
        
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            return {
                "status": "no_model",
                "predictions": []
            }
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        X = np.array(features_list, dtype=np.float64)
        X_scaled = scaler.transform(X)
        
        probas = model.predict_proba(X_scaled)
        
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday",
                     "Friday", "Saturday", "Sunday"]
        
        predictions = []
        for i, proba in enumerate(probas):
            predictions.append({
                "day": day_names[i],
                "probability": round(float(proba[1]) * 100, 1),
                "prediction": "likely_complete" if proba[1] > 0.5 else "likely_skip"
            })
        
        avg_probability = round(float(np.mean([p["probability"] for p in predictions])), 1)
        
        return {
            "status": "predicted",
            "predictions": predictions,
            "average_probability": avg_probability,
            "best_day": max(predictions, key=lambda x: x["probability"])["day"],
            "hardest_day": min(predictions, key=lambda x: x["probability"])["day"]
        }
    
    def get_feature_vector_for_date(self, completions_set: set, target_date_str: str,
                                     habit_created: str = None) -> list:
        """
        Generate feature vector for a specific date.
        Used for both training and prediction.
        """
        from datetime import datetime, timedelta
        
        date = datetime.strptime(target_date_str, "%Y-%m-%d").date()
        
        day_of_week = date.weekday()
        day_of_month = date.day
        month = date.month
        is_weekend = 1 if day_of_week >= 5 else 0
        
        last_1 = sum(1 for j in range(1, 2)
                    if (date - timedelta(days=j)).isoformat() in completions_set)
        last_3 = sum(1 for j in range(1, 4)
                    if (date - timedelta(days=j)).isoformat() in completions_set)
        last_7 = sum(1 for j in range(1, 8)
                    if (date - timedelta(days=j)).isoformat() in completions_set)
        
        streak = 0
        for j in range(1, 60):
            if (date - timedelta(days=j)).isoformat() in completions_set:
                streak += 1
            else:
                break
        
        return [day_of_week, day_of_month, month, is_weekend,
                last_1, last_3, last_7, streak]


class InsightGenerator:
    """Generates human-readable insights from ML analysis."""
    
    @staticmethod
    def generate_insights(training_result: dict, week_prediction: dict,
                          stats: dict) -> list:
        """Generate actionable insights for the user."""
        insights = []
        
        # From training results
        if training_result.get("status") == "trained":
            importance = training_result.get("feature_importance", [])
            
            if importance:
                top = importance[0]
                if top[0] == "is_weekend" and top[1] > 0.2:
                    insights.append({
                        "icon": "📅",
                        "text": f"Weekend patterns strongly influence this habit (importance: {top[1]*100:.0f}%). "
                                f"Try setting weekend-specific reminders."
                    })
                elif top[0] == "current_streak" and top[1] > 0.2:
                    insights.append({
                        "icon": "🔥",
                        "text": f"Your streak momentum is the strongest predictor (importance: {top[1]*100:.0f}%). "
                                f"Keeping the streak alive is your best strategy!"
                    })
                elif top[0] == "last_7_days" and top[1] > 0.2:
                    insights.append({
                        "icon": "📊",
                        "text": f"Your 7-day pattern is the strongest signal (importance: {top[1]*100:.0f}%). "
                                f"Consistency this week predicts next week's success."
                    })
                elif top[0] == "day_of_week" and top[1] > 0.2:
                    insights.append({
                        "icon": "📆",
                        "text": f"Specific days of the week matter most (importance: {top[1]*100:.0f}%). "
                                f"Identify your strong days and plan around weak ones."
                    })
            
            if training_result.get("predictability_score", 0) > 80:
                insights.append({
                    "icon": "🎯",
                    "text": f"This habit is highly predictable (score: {training_result['predictability_score']}%). "
                            f"The ML model can reliably forecast your behavior."
                })
            elif training_result.get("predictability_score", 0) > 60:
                insights.append({
                    "icon": "📈",
                    "text": f"This habit is moderately predictable (score: {training_result['predictability_score']}%). "
                            f"Building more consistency will improve predictions."
                })
        
        # From week predictions
        if week_prediction.get("status") == "predicted":
            preds = week_prediction.get("predictions", [])
            if preds:
                best = week_prediction.get("best_day", "")
                hardest = week_prediction.get("hardest_day", "")
                insights.append({
                    "icon": "⭐",
                    "text": f"Best predicted day: {best}. Hardest: {hardest}. "
                            f"Plan extra motivation for {hardest}."
                })
        
        # From stats
        if stats.get("current_streak", 0) >= 7:
            insights.append({
                "icon": "🏆",
                "text": f"Amazing! You're on a {stats['current_streak']}-day streak! "
                        f"Research shows 21+ days builds lasting habits."
            })
        elif stats.get("current_streak", 0) >= 3:
            insights.append({
                "icon": "💪",
                "text": f"Nice {stats['current_streak']}-day streak! Keep going - "
                        f"momentum is building."
            })
        
        if stats.get("longest_streak", 0) > stats.get("current_streak", 0) * 2:
            insights.append({
                "icon": "🔄",
                "text": f"Your longest streak was {stats['longest_streak']} days. "
                        f"You've done it before - you can do it again!"
            })
        
        if stats.get("rate_30_days", 0) >= 80:
            insights.append({
                "icon": "✅",
                "text": f"Excellent 30-day completion rate: {stats['rate_30_days']}%. "
                        f"You're in the top performer zone!"
            })
        elif stats.get("rate_30_days", 0) < 30 and stats.get("total_completions", 0) > 0:
            insights.append({
                "icon": "💡",
                "text": f"Your 30-day rate is {stats['rate_30_days']}%. "
                        f"Try starting smaller - even a 2-minute version counts!"
            })
        
        if not insights:
            insights.append({
                "icon": "🌱",
                "text": "Start logging completions to unlock personalized ML insights!"
            })
        
        return insights
