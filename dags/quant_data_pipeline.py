"""Daily source ingestion, policy cleaning, Spark validation, and warehouse publication."""

from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param


with DAG(
    dag_id="quant_data_pipeline",
    start_date=pendulum.datetime(2026, 10, 3, tz="Asia/Bangkok"),
    schedule="0 6 * * *",
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5),
                  "execution_timeout": timedelta(hours=2)},
    params={"skip_ingest": Param(False, type="boolean",
                                 description="Use the existing nine raw CSVs without downloading.")},
    tags=["quant", "etl", "spark"],
) as dag:
    ingest = BashOperator(
        task_id="ingest_raw",
        env={"SKIP_INGEST": "{{ params.skip_ingest | lower }}"},
        append_env=True,
        bash_command="""
set -euo pipefail
if [ "$SKIP_INGEST" = "true" ]; then
    echo "Using existing raw snapshot"
else
    python -m quant.data.pipeline.raw_ingestion --all --strict --max-retries 3
fi
""",
    )
    clean = BashOperator(
        task_id="clean_data",
        bash_command="set -euo pipefail\npython -m quant.data.pipeline.clean_pipeline",
    )
    validate = BashOperator(
        task_id="validate_with_spark",
        bash_command="""
set -euo pipefail
spark-submit --master spark://spark-master:7077 --deploy-mode client \\
    --conf spark.authenticate=true \\
    --conf spark.authenticate.secret="$SPARK_AUTH_SECRET" \\
    --conf spark.driver.host=airflow-scheduler \\
    --conf spark.driver.bindAddress=0.0.0.0 \\
    --conf spark.cores.max=1 --conf spark.executor.cores=1 \\
    --driver-memory 512m --executor-memory 512m \\
    /opt/quant/src/quant/data/pipeline/spark_validate.py
""",
    )
    load = BashOperator(
        task_id="load_warehouse",
        bash_command="set -euo pipefail\npython -m quant.data.pipeline.db_loader --load-all",
    )
    ingest >> clean >> validate >> load
