FROM apache/airflow:3.1.0-python3.11

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless git \
    && rm -rf /var/lib/apt/lists/*

RUN java_path="$(readlink -f "$(command -v java)")" \
    && ln -s "$(dirname "$(dirname "$java_path")")" /opt/java

ENV JAVA_HOME=/opt/java

USER airflow

COPY docker/airflow/requirements.txt /tmp/pipeline-requirements.txt
RUN pip install --no-cache-dir "apache-airflow==3.1.0" -r /tmp/pipeline-requirements.txt
