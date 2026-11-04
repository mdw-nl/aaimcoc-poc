FROM python:3.12-slim

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml /app/
COPY v6_aaimcoc /app/v6_aaimcoc
RUN pip install --no-cache-dir /app

ENV PKG_NAME=v6_aaimcoc
CMD ["python", "-c", "from vantage6.algorithm.tools.wrap import wrap_algorithm; wrap_algorithm()"]
