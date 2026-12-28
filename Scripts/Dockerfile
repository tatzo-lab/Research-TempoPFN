# Linux CPU environment for the experiments. Build from Scripts/:
#   docker build -t tempopfn-cpu .
FROM python:3.12-slim
COPY requirements.txt requirements-api.txt /tmp/
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && pip install --no-cache-dir -r /tmp/requirements.txt -r /tmp/requirements-api.txt
WORKDIR /work/Scripts
ENV PYTHONPATH=.
