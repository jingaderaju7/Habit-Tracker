"""
Habit Tracker - Data Models & Storage
Uses JSON-based storage for simplicity (no database setup required).
"""

import json
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import random


DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
HABITS_FILE = os.path.join(DATA_DIR, 'habits.json')
COMPLETIONS_FILE = os.path.join(DATA_DIR, 'completions.json')


def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _load_json(filepath: str) -> dict:
    if not os.path.exists(filepath):
        return {}
    with open(filepath, 'r') as f:
        return json.load(f)


def _save_json(filepath: str, data: dict):
    _ensure_data_dir()
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


class Habit:
    """Represents a single habit to track."""
    
    def __init__(self, name: str, category: str = "General", color: str = "#4CAF50",
                 habit_id: str = None):
        self.id = habit_id or f"habit_{datetime.now().strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"
        self.name = name
        self.category = category
        self.color = color
        self.created_at = datetime.now().isoformat()
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "color": self.color,
            "created_at": self.created_at
        }
    
    @staticmethod
    def from_dict(data: dict) -> 'Habit':
        habit = Habit(data['name'], data.get('category', 'General'),
                      data.get('color', '#4CAF50'), data['id'])
        habit.created_at = data.get('created_at', datetime.now().isoformat())
        return habit


class HabitManager:
    """Manages all habit CRUD operations and completion tracking."""
    
    def __init__(self):
        _ensure_data_dir()
        self.habits: Dict[str, Habit] = {}
        self.completions: Dict[str, set] = {}  # {habit_id: {date_str, date_str, ...}}
        self._load_data()
    
    def _load_data(self):
        habits_data = _load_json(HABITS_FILE)
        completions_data = _load_json(COMPLETIONS_FILE)
        
        for hid, hdata in habits_data.items():
            self.habits[hid] = Habit.from_dict(hdata)
        
        for hid, dates in completions_data.items():
            self.completions[hid] = set(dates)
    
    def _save_habits(self):
        _save_json(HABITS_FILE, {hid: h.to_dict() for hid, h in self.habits.items()})
    
    def _save_completions(self):
        _save_json(COMPLETIONS_FILE, {hid: list(dates) for hid, dates in self.completions.items()})
    
    # ---- Habit CRUD ----
    
    def add_habit(self, name: str, category: str = "General", color: str = "#4CAF50") -> Habit:
        habit = Habit(name, category, color)
        self.habits[habit.id] = habit
        self.completions[habit.id] = set()
        self._save_habits()
        self._save_completions()
        return habit
    
    def delete_habit(self, habit_id: str) -> bool:
        if habit_id in self.habits:
            del self.habits[habit_id]
            if habit_id in self.completions:
                del self.completions[habit_id]
            self._save_habits()
            self._save_completions()
            return True
        return False
    
    def get_all_habits(self) -> List[Habit]:
        return list(self.habits.values())
    
    def get_habit(self, habit_id: str) -> Optional[Habit]:
        return self.habits.get(habit_id)
    
    # ---- Completions ----
    
    def toggle_completion(self, habit_id: str, date_str: str) -> bool:
        """Toggle a habit completion for a given date. Returns True if completed."""
        if habit_id not in self.completions:
            self.completions[habit_id] = set()
        
        if date_str in self.completions[habit_id]:
            self.completions[habit_id].remove(date_str)
            self._save_completions()
            return False
        else:
            self.completions[habit_id].add(date_str)
            self._save_completions()
            return True
    
    def is_completed(self, habit_id: str, date_str: str) -> bool:
        return habit_id in self.completions and date_str in self.completions[habit_id]
    
    # ---- Analytics ----
    
    def get_streak(self, habit_id: str) -> int:
        """Calculate the current consecutive-day streak for a habit."""
        if habit_id not in self.completions:
            return 0
        
        dates = sorted(self.completions[habit_id], reverse=True)
        if not dates:
            return 0
        
        streak = 0
        today = datetime.now().date()
        check_date = today
        
        # Check if today or yesterday is completed (streak is still alive)
        today_str = today.isoformat()
        yesterday_str = (today - timedelta(days=1)).isoformat()
        
        if today_str not in dates and yesterday_str not in dates:
            return 0
        
        if yesterday_str in dates and today_str not in dates:
            check_date = today - timedelta(days=1)
        elif today_str not in dates:
            return 0
        
        while True:
            if check_date.isoformat() in dates:
                streak += 1
                check_date -= timedelta(days=1)
            else:
                break
        
        return streak
    
    def get_longest_streak(self, habit_id: str) -> int:
        """Calculate the longest streak ever for a habit."""
        if habit_id not in self.completions:
            return 0
        
        dates = sorted(self.completions[habit_id])
        if not dates:
            return 0
        
        longest = 1
        current = 1
        
        for i in range(1, len(dates)):
            prev = datetime.strptime(dates[i-1], "%Y-%m-%d").date()
            curr = datetime.strptime(dates[i], "%Y-%m-%d").date()
            
            if (curr - prev).days == 1:
                current += 1
                longest = max(longest, current)
            elif (curr - prev).days > 1:
                current = 1
        
        return longest if dates else 0
    
    def get_heatmap_data(self, habit_id: str, days: int = 365) -> List[dict]:
        """Get heatmap data for the last N days."""
        today = datetime.now().date()
        data = []
        completions_set = self.completions.get(habit_id, set())
        
        for i in range(days - 1, -1, -1):
            date = today - timedelta(days=i)
            date_str = date.isoformat()
            completed = date_str in completions_set
            data.append({
                "date": date_str,
                "completed": completed,
                "count": 1 if completed else 0
            })
        
        return data
    
    def get_weekly_data(self, habit_id: str, weeks: int = 8) -> List[dict]:
        """Get weekly completion data for bar chart."""
        today = datetime.now().date()
        weekly_data = []
        completions_set = self.completions.get(habit_id, set())
        
        for w in range(weeks - 1, -1, -1):
            week_start = today - timedelta(days=today.weekday() + w * 7)
            week_end = week_start + timedelta(days=6)
            
            completed = 0
            total = 7
            for d in range(7):
                check_date = week_start + timedelta(days=d)
                if check_date.isoformat() in completions_set:
                    completed += 1
                # Don't count future days
                if check_date > today:
                    total -= 1
            
            completion_rate = (completed / total * 100) if total > 0 else 0
            weekly_data.append({
                "week_label": f"{week_start.strftime('%b %d')} - {week_end.strftime('%b %d')}",
                "completed": completed,
                "total": total,
                "rate": round(completion_rate, 1)
            })
        
        return weekly_data
    
    def get_all_heatmap_data(self, days: int = 365) -> List[dict]:
        """Get combined heatmap data across all habits."""
        today = datetime.now().date()
        data = []
        
        for i in range(days - 1, -1, -1):
            date = today - timedelta(days=i)
            date_str = date.isoformat()
            count = 0
            total = len(self.habits)
            
            for hid in self.habits:
                if hid in self.completions and date_str in self.completions[hid]:
                    count += 1
            
            data.append({
                "date": date_str,
                "count": count,
                "total": total,
                "level": 0 if total == 0 else min(4, count * 4 // max(1, total))
            })
        
        return data
    
    def get_habit_stats(self, habit_id: str) -> dict:
        """Get comprehensive statistics for a habit."""
        habit = self.habits.get(habit_id)
        if not habit:
            return {}
        
        completions_set = self.completions.get(habit_id, set())
        total_completions = len(completions_set)
        
        # Completion rate for last 30 days
        today = datetime.now().date()
        last_30 = [(today - timedelta(days=i)).isoformat() for i in range(30)]
        recent_completions = sum(1 for d in last_30 if d in completions_set)
        rate_30 = round(recent_completions / 30 * 100, 1) if last_30 else 0
        
        return {
            "habit": habit.to_dict(),
            "total_completions": total_completions,
            "current_streak": self.get_streak(habit_id),
            "longest_streak": self.get_longest_streak(habit_id),
            "rate_30_days": rate_30,
            "recent_completions": recent_completions
        }
    
    def get_ml_training_data(self, habit_id: str, days: int = 180) -> dict:
        """Prepare training data for the ML prediction model."""
        today = datetime.now().date()
        completions_set = self.completions.get(habit_id, set())
        
        features = []
        labels = []
        
        for i in range(days - 1, -1, -1):
            date = today - timedelta(days=i)
            date_str = date.isoformat()
            
            # Feature engineering
            day_of_week = date.weekday()  # 0=Mon, 6=Sun
            day_of_month = date.day
            month = date.month
            is_weekend = 1 if day_of_week >= 5 else 0
            
            # Lookback features: completions in last 1, 3, 7 days
            last_1 = sum(1 for j in range(1, 2)
                        if (date - timedelta(days=j)).isoformat() in completions_set)
            last_3 = sum(1 for j in range(1, 4)
                        if (date - timedelta(days=j)).isoformat() in completions_set)
            last_7 = sum(1 for j in range(1, 8)
                        if (date - timedelta(days=j)).isoformat() in completions_set)
            
            # Streak up to that point
            streak = 0
            for j in range(1, 60):
                if (date - timedelta(days=j)).isoformat() in completions_set:
                    streak += 1
                else:
                    break
            
            features.append([day_of_week, day_of_month, month, is_weekend,
                           last_1, last_3, last_7, streak])
            labels.append(1 if date_str in completions_set else 0)
        
        return {
            "features": features,
            "labels": labels,
            "dates": [(today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
        }
