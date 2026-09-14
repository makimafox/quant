FROM apache/airflow:3.1.0-python3.10

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

RUN java_path="$(readlink -f "$(command -v java)")" \
    && ln -s "$(dirname "$(dirname "$java_path")")" /opt/java

ENV JAVA_HOME=/opt/java

USER airflow

RUN pip install --no-cache-dir apache-airflow-providers-apache-spark pyspark==4.0.1 pandas numpy scipy pyarrow