# airflow/dags/pdm_batch_training.py
from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

DEFAULT_ARGS = {"owner": "ml", "retries": 0}

with DAG(
    dag_id="pdm_batch_training",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2024, 1, 1),
    schedule_interval="@daily",
    catchup=False,
    tags=["pdm", "batch"],
) as dag:
    # Common env: import path + single-thread numeric libs + quiet git
    ENV_BASE = (
        "export PYTHONPATH=$PYTHONPATH:/opt/project && "
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && "
        "export ARROW_NUM_THREADS=1 PYARROW_IGNORE_TIMEZONE=1 && "
        "export GIT_PYTHON_REFRESH=quiet"
    )

    # Light env: reduce window ONLY for heavy data building steps
    ENV_LIGHT = f"{ENV_BASE} && export LIGHT_MODE=1 LIGHT_DAYS=90"

    preprocess = BashOperator(
        task_id="preprocess",
        bash_command=f"{ENV_LIGHT} && cd /opt/project && python -m src.pm.run_preprocess",
        env={"MLFLOW_TRACKING_URI": "http://mlflow:5000"},
    )

    build_dataset = BashOperator(
        task_id="build_dataset",
        bash_command=f"{ENV_LIGHT} && cd /opt/project && python -m src.pm.dataset",
        env={"MLFLOW_TRACKING_URI": "http://mlflow:5000"},
    )

    # IMPORTANT: train runs WITHOUT LIGHT_MODE to avoid empty training set
    train = BashOperator(
        task_id="train_model",
        bash_command=f"{ENV_BASE} && cd /opt/project && python scripts/train.py --model logreg",
        env={"MLFLOW_TRACKING_URI": "http://mlflow:5000"},
    )

    preprocess >> build_dataset >> train