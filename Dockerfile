FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install --no-cache-dir ".[vision,export]"
COPY configs ./configs
COPY scripts ./scripts
RUN useradd --create-home appuser && mkdir -p /app/data /app/runs /app/models /app/.local && chown -R appuser:appuser /app
USER appuser
EXPOSE 8765
# Bind inside the container; compose publishes this only to the host loopback address.
CMD ["python","-m","uvicorn","footfall.container_app:app","--host","0.0.0.0","--port","8765"]
