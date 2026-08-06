# CPU reproducible image. For GPU, switch base to nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04
# and `pip install mamba-ssm causal-conv1d`, then set model.use_fast_kernel=true.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .
ENV PYTHONPATH=/app

# Default: run the full synthetic reproduction
CMD ["bash", "scripts/run_all.sh"]
