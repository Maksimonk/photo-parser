# bgremove — отделение человека от фона (D-093). Внутри только сервис: модель BiRefNet-portrait (MIT),
# HTTP API, ключи. Память: ≈ 7,5 ГБ на один снимок в работе (BGREMOVE_WORKERS=1), ≈ 1,5 ГБ в простое.
# Сборка:
#   CPU: docker build -t bgremove code/bgremove
#   GPU: docker build -t bgremove:gpu --build-arg ORT_PACKAGE="onnxruntime-gpu[cuda,cudnn]" code/bgremove
#        (запуск с --gpus all; нужен драйвер NVIDIA и nvidia-container-toolkit на хосте)
FROM python:3.12-slim

ARG ORT_PACKAGE=onnxruntime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    BGREMOVE_MODELS_DIR=/models BGREMOVE_PORT=8080 \
    MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=0

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt "${ORT_PACKAGE}>=1.20"
COPY bgremove /app/bgremove

# веса не в образе: том /models, при первом старте скачиваются и проверяются по sha256
RUN useradd --system --uid 10001 --home /app bgremove && mkdir -p /models && chown bgremove /models
USER bgremove
WORKDIR /app
VOLUME ["/models"]
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4)" || exit 1
CMD ["python", "-m", "bgremove", "serve"]
