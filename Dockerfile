FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    MPLBACKEND=Agg

WORKDIR /app
COPY requirements-queue.txt .
RUN pip install --no-cache-dir -r requirements-queue.txt

COPY src ./src
COPY app ./app
COPY configs ./configs
COPY tests ./tests
COPY scripts ./scripts

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# Dashboard by default; override to run tests or experiments, e.g.
#   docker run --rm queue-analytics python scripts/run_tests.py --ignore=tests/test_tracking.py
#   docker run --rm -v $PWD/outputs:/app/outputs queue-analytics \
#       python -m queue_analytics experiment --config configs/experiments/sim_baseline.yaml --figures
CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
#   docker run --rm -v $PWD/outputs:/app/outputs queue-analytics \
#       python -m queue_analytics render --simulate --seed 100 --out outputs/queue_analytics/queue_demo.mp4
