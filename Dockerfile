# Runtime dependencies and the installed package are shared by test and runtime stages.
FROM python:3.11-slim-bookworm AS builder
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/venv/bin:$PATH"
WORKDIR /build
RUN python -m venv /opt/venv
COPY requirements.runtime.lock ./
RUN pip install --no-cache-dir -r requirements.runtime.lock
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps .

# CI builds this target to run offline tests and verify the image's packaged resources.
FROM builder AS test
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock
COPY prompts/ ./prompts/
COPY data/ ./data/
COPY config/ ./config/
COPY ci/ ./ci/
COPY tests/ ./tests/
COPY examples/billing_email.txt ./examples/billing_email.txt
COPY Dockerfile .dockerignore ./
COPY .github/ ./.github/
RUN python -m pytest -q && ruff check . && ruff format --check .

FROM python:3.11-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"
WORKDIR /app
RUN groupadd --gid 10001 evaluator \
    && useradd --uid 10001 --gid evaluator --create-home evaluator \
    && mkdir -p /app/artifacts \
    && chown evaluator:evaluator /app/artifacts
COPY --from=builder /opt/venv /opt/venv
COPY prompts/ ./prompts/
COPY data/ ./data/
COPY config/ ./config/
USER 10001:10001
VOLUME ["/app/artifacts"]
ENTRYPOINT ["model-regression"]
CMD ["evaluate"]
