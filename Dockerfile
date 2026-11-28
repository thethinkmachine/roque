FROM python:3.12-slim
# CPU-only PyTorch by default (far smaller than the CUDA wheels). For GPU serving, build with
# --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 (or the CUDA build you need).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir torch --index-url "$TORCH_INDEX_URL" \
 && pip install --no-cache-dir .
ENV ROQUE_CHECKPOINT=/app/artifacts/best.pt
EXPOSE 8000
# Healthy only when a checkpoint is loaded (/ready returns 503 otherwise).
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"
CMD ["roque", "serve", "--host", "0.0.0.0", "--port", "8000", "--checkpoint", "/app/artifacts/best.pt"]
