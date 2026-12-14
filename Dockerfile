FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=7860

WORKDIR /app

# Install minimal runtime libraries for NumPy/SciPy/Matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.txt

COPY dci_qa_studio ./dci_qa_studio
COPY web ./web
COPY sample_test_files ./sample_test_files
RUN pip install --no-cache-dir --no-deps .

# Create non-root user for Hugging Face Spaces / hardened cloud hosting
RUN useradd -m -u 1000 user && mkdir -p /tmp/numba_cache /tmp/matplotlib && chown -R user:user /app /tmp/numba_cache /tmp/matplotlib
USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn dci_qa_studio.server:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --log-level warning"]
