from datetime import datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG


def get_spark_job_path() -> Path:
    return Path(__file__).resolve().with_name("spark_job.py")


spark_job_path = get_spark_job_path()
spark_submit_command = f"""
set -euo pipefail
echo "Running Spark job: {spark_job_path}"
test -r "{spark_job_path}"
spark-submit --master spark://spark-master:7077 \\
    --conf spark.authenticate=true \\
    --conf spark.authenticate.secret="$SPARK_AUTH_SECRET" \\
    --conf spark.driver.memory=512m \\
    --conf spark.driver.memoryOverhead=256m \\
    --conf spark.executor.memory=512m \\
    --conf spark.executor.memoryOverhead=256m \\
    "{spark_job_path}"
echo "Spark job completed successfully"
"""


with DAG(
    dag_id="example_spark_job",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["spark"],
) as dag:
    submit_spark_job = BashOperator(
        task_id="submit_spark_job",
        bash_command=spark_submit_command,
    )