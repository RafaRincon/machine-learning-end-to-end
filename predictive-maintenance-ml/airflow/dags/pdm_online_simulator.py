# Sends synthetic requests to the API every 5 minutes and posts delayed feedback.

from datetime import datetime, timedelta
import json, random
import requests
from airflow import DAG
from airflow.operators.python import PythonOperator

API_URL = "http://api:8000"

def gen_payload():
    # Simple synthetic generator; adjust ranges to your telemetry distribution
    return {
        "machineid": random.randint(1, 100),
        "volt": round(random.uniform(150, 200), 2),
        "rotate": round(random.uniform(350, 500), 2),
        "pressure": round(random.uniform(90, 120), 2),
        "vibration": round(random.uniform(20, 60), 2),
        "model": random.choice(["model1", "model2", "model3", "model4"]),
        "age": random.randint(1, 20),
    }

def send_predict_batch(n: int = 10):
    for _ in range(n):
        payload = gen_payload()
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        r.raise_for_status()

def send_feedback_sample(sample_rate: float = 0.3):
    # Post ground-truth for a random subset to simulate delayed labels
    now_iso = (datetime.utcnow() + timedelta(minutes=5)).isoformat() + "Z"
    # small number of feedbacks
    for _ in range(3):
        if random.random() < sample_rate:
            fb = {
                "machineid": random.randint(1, 100),
                "event_time": now_iso,
                "y_true": random.choice([0, 1])  # random truth for demo
            }
            r = requests.post(f"{API_URL}/feedback", json=fb, timeout=5)
            r.raise_for_status()

DEFAULT_ARGS = {"owner": "ml", "retries": 0}
with DAG(
    dag_id="pdm_online_simulator",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2024, 1, 1),
    schedule_interval="*/5 * * * *",  # every 5 minutes
    catchup=False,
    tags=["pdm", "online", "sim"],
) as dag:
    t_predict = PythonOperator(
        task_id="send_predicts",
        python_callable=send_predict_batch,
        op_kwargs={"n": 15},
    )
    t_feedback = PythonOperator(
        task_id="send_feedback",
        python_callable=send_feedback_sample,
        op_kwargs={"sample_rate": 0.4},
    )
    t_predict >> t_feedback