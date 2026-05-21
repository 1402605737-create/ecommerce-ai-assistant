import os
import sqlite3
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "feedback.db")


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            mode TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            rating TEXT NOT NULL,
            category TEXT,
            turn_index INTEGER DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_feedback_ts ON feedback(timestamp);
        CREATE INDEX IF NOT EXISTS idx_feedback_mode ON feedback(mode);
        CREATE INDEX IF NOT EXISTS idx_feedback_rating ON feedback(rating);
    """)
    conn.commit()
    conn.close()


def save_feedback(mode, question, answer, rating, category=None, turn_index=0):
    init_db()
    conn = _get_conn()
    conn.execute(
        "INSERT INTO feedback (timestamp, mode, question, answer, rating, category, turn_index) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (datetime.now().isoformat(), mode, question, answer, rating, category, turn_index),
    )
    conn.commit()
    conn.close()


def get_stats():
    init_db()
    conn = _get_conn()

    total = conn.execute("SELECT COUNT(*) as c FROM feedback").fetchone()["c"]

    if total == 0:
        conn.close()
        return {
            "total": 0, "satisfaction_rate": 0, "like_count": 0, "dislike_count": 0,
            "rag_total": 0, "rag_like": 0,
            "agent_total": 0, "agent_like": 0,
            "daily_trend": [], "by_mode": [], "by_category": [],
        }

    like = conn.execute("SELECT COUNT(*) as c FROM feedback WHERE rating='like'").fetchone()["c"]
    dislike = conn.execute("SELECT COUNT(*) as c FROM feedback WHERE rating='dislike'").fetchone()["c"]
    satisfaction = round(like / total * 100, 1) if total > 0 else 0

    rag_total = conn.execute("SELECT COUNT(*) as c FROM feedback WHERE mode='RAG'").fetchone()["c"]
    rag_like = conn.execute("SELECT COUNT(*) as c FROM feedback WHERE mode='RAG' AND rating='like'").fetchone()["c"]

    agent_total = conn.execute("SELECT COUNT(*) as c FROM feedback WHERE mode='Agent'").fetchone()["c"]
    agent_like = conn.execute("SELECT COUNT(*) as c FROM feedback WHERE mode='Agent' AND rating='like'").fetchone()["c"]

    daily = conn.execute("""
        SELECT date(timestamp) as day, rating, COUNT(*) as cnt
        FROM feedback
        GROUP BY day, rating
        ORDER BY day DESC
        LIMIT 30
    """).fetchall()

    daily_trend = {}
    for row in daily:
        day = row["day"]
        if day not in daily_trend:
            daily_trend[day] = {"like": 0, "dislike": 0}
        daily_trend[day][row["rating"]] = row["cnt"]

    by_mode = conn.execute("""
        SELECT mode, rating, COUNT(*) as cnt
        FROM feedback
        GROUP BY mode, rating
    """).fetchall()

    by_category = conn.execute("""
        SELECT category, COUNT(*) as cnt
        FROM feedback
        WHERE category IS NOT NULL
        GROUP BY category
        ORDER BY cnt DESC
        LIMIT 10
    """).fetchall()

    recent = conn.execute("""
        SELECT question, rating, timestamp, mode
        FROM feedback
        ORDER BY id DESC
        LIMIT 30
    """).fetchall()

    conn.close()

    return {
        "total": total,
        "satisfaction_rate": satisfaction,
        "like_count": like,
        "dislike_count": dislike,
        "rag_total": rag_total,
        "rag_like": rag_like,
        "agent_total": agent_total,
        "agent_like": agent_like,
        "daily_trend": [{"day": k, "like": v["like"], "dislike": v["dislike"]} for k, v in sorted(daily_trend.items())],
        "by_mode": [dict(r) for r in by_mode],
        "by_category": [dict(r) for r in by_category],
        "recent_feedback": [dict(r) for r in recent],
    }
