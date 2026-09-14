from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG


with DAG(
    dag_id="example_spark_job",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["spark"],
) as dag:
    submit_spark_job = BashOperator(
        task_id="submit_spark_job",
        bash_command=(
            "spark-submit --master spark://spark-master:7077 "
            "--conf spark.authenticate=true "
            "--conf spark.authenticate.secret=\"$SPARK_AUTH_SECRET\" "
            "/opt/airflow/dags/spark_job.py"
        ),
    )