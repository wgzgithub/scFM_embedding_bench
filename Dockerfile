FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/embedding-bench
COPY envs/embedding_bench_v0.1.1.lock.txt /tmp/embedding-bench.lock.txt
RUN python -m pip install --no-cache-dir -r /tmp/embedding-bench.lock.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps .

ENTRYPOINT ["embedding-bench"]
CMD ["--help"]
