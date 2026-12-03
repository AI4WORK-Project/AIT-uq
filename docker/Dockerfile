# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.11.32 AS uv
FROM python:3.10-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    MPLBACKEND=Agg \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/mccp-matplotlib \
    YOLO_CONFIG_DIR=/tmp/mccp-ultralytics \
    TORCH_HOME=/tmp/mccp-torch \
    XDG_CACHE_HOME=/tmp/mccp-cache \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

ENV PATH="/opt/venv/bin:${PATH}"

COPY --from=uv /uv /uvx /usr/local/bin/

# The unchanged MCCP core also imports its vision dependencies for regression.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Reuse the project's exact dependency lock; never copy a host virtualenv.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CACHE_DIR=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --python /usr/local/bin/python3.10

# Source files are retained because run metadata records their SHA-256 hashes.
COPY README.md LICENSE ./
COPY configs/__init__.py configs/hygeia_healthcare.yaml configs/hygeia_education.yaml ./configs/
COPY healthcare/ ./healthcare/
COPY mccp_lib/ ./mccp_lib/
COPY scripts/ ./scripts/

RUN python -c "import xgboost, catboost" \
    && python scripts/run_healthcare.py --help > /dev/null \
    && python scripts/run_train_healthcare.py --help > /dev/null \
    && python scripts/run_calibrate_healthcare.py --help > /dev/null \
    && python scripts/run_prediction_healthcare.py --help > /dev/null \
    && python scripts/plot_prediction_intervals.py --help > /dev/null \
    && python scripts/plot_baseline_band.py --help > /dev/null \
    && rm -rf /tmp/mccp-matplotlib /tmp/mccp-ultralytics /tmp/mccp-torch /tmp/mccp-cache

# Pass a script followed by its normal CLI arguments. Inputs and results are
# supplied with bind mounts; no dataset, fitted model or result is in the image.
ENTRYPOINT ["python"]
CMD ["scripts/run_healthcare.py", "--help"]
