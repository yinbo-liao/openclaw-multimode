# === Stage 1: Build dependencies ===
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    make \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# === Stage 2: Production runtime ===
FROM python:3.11-slim

WORKDIR /app

# Install runtime system dependencies for PaddleOCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    fonts-noto-cjk \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local

# Ensure scripts in .local are usable
ENV PATH=/root/.local/bin:$PATH

# Pre-download PaddleOCR models (can fail gracefully if offline)
RUN python -c "from paddleocr import PaddleOCR; PaddleOCR(use_angle_cls=True, lang='ch', show_log=False); print('PaddleOCR models ready')" || echo "Model download deferred (will download on first use)"

# Copy application code
COPY . .

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash openclaw \
    && chown -R openclaw:openclaw /app

# Switch to non-root user
USER openclaw

# Create data directory
RUN mkdir -p /app/data /app/uploads

# Environment
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DATABASE_URL=sqlite+aiosqlite:///app/data/openclaw_memory.db

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import asyncio; from storage.database import db_manager; asyncio.run(db_manager.health_check()); print('healthy')" || exit 1

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
