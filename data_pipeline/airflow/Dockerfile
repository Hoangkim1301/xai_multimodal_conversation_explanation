# Airflow and the pipeline get separate environments, so their dependencies cannot conflict.
FROM apache/airflow:3.1.8-python3.12
USER root
RUN mkdir -p /opt/pipeline && chown airflow /opt/pipeline
USER airflow
COPY requirements.txt /opt/pipeline/requirements.txt
RUN python -m venv /opt/pipeline/venv \
    && /opt/pipeline/venv/bin/pip install --no-cache-dir -r /opt/pipeline/requirements.txt
