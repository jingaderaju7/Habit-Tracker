"""
Sample Data Generator - Creates realistic habit data for ML demonstration.
Generates 90 days of synthetic completion data with realistic patterns.
"""

import random
from datetime import datetime, timedelta


def generate_sample_habits(manager):
    """
    Generate sample habits with realistic completion patterns.
    
    Patterns used:
    - 'exercise': Higher on weekdays (70%), lower weekends (30%)
    - 'reading': Consistent daily habit (~65%)
    - 'meditation': Morning routine, slight weekend dip
    - 'water_intake': Very consistent (~85%), slightly less on weekends
    - 'journaling': Low consistency (~40%), better on weekends
    """
    
    habits_config = [
        {"name": "Exercise", "category": "Fitness", "color": "#e74c3c",
         "weekday_prob": 0.72, "weekend_prob": 0.35, "streak_boost": 0.1},
        {"name": "Read 30 mins", "category": "Learning", "color": "#3498db",
         "weekday_prob": 0.65, "weekend_prob": 0.55, "streak_boost": 0.08},
        {"name": "Meditation", "category": "Wellness", "color": "#9b59b6",
         "weekday_prob": 0.70, "weekend_prob": 0.50, "streak_boost": 0.12},
        {"name": "Drink 8 glasses", "category": "Health", "color": "#2ecc71",
         "weekday_prob": 0.85, "weekend_prob": 0.70, "streak_boost": 0.05},
        {"name": "Journal Writing", "category": "Mindfulness", "color": "#f39c12",
         "weekday_prob": 0.35, "weekend_prob": 0.60, "streak_boost": 0.06},
    ]
    
    created = []
    today = datetime.now().date()
    days_back = 120  # Generate 4 months of data
    
    for config in habits_config:
        habit = manager.add_habit(config['name'], config['category'], config['color'])
        created.append(habit.to_dict())
        
        streak = 0
        completions = []
        
        for i in range(days_back, 0, -1):
            date = today - timedelta(days=i)
            date_str = date.isoformat()
            is_weekend = date.weekday() >= 5
            
            base_prob = config['weekend_prob'] if is_weekend else config['weekday_prob']
            # Streak momentum effect
            streak_bonus = min(0.15, streak * config['streak_boost'])
            prob = base_prob + streak_bonus
            
            # Add some randomness
            prob += random.uniform(-0.1, 0.1)
            prob = max(0.05, min(0.95, prob))
            
            completed = random.random() < prob
            
            if completed:
                completions.append(date_str)
                streak += 1
            else:
                streak = 0
        
        # Save completions
        for date_str in completions:
            manager.toggle_completion(habit.id, date_str)
    
    return {
        "success": True,
        "message": f"Generated {len(created)} sample habits with {days_back} days of data.",
        "habits": created
    }
