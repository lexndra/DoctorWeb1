# Образ CLI и веб-интерфейса. Команды сборки и запуска описаны в README.md.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/app \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

COPY requirements.txt requirements-lm.txt requirements-images.txt ./
RUN pip install -r requirements.txt

ARG WITH_LM=0
ARG WITH_IMAGES=0

# Системные библиотеки нужны только OpenCV/EasyOCR (анализ изображений)
RUN if [ "$WITH_IMAGES" = "1" ]; then \
        apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
        && rm -rf /var/lib/apt/lists/*; \
    fi

# Устанавливаем CPU-сборки из индекса PyTorch перед остальными зависимостями.
RUN if [ "$WITH_IMAGES" = "1" ]; then \
        pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
        && pip install -r requirements-images.txt; \
    elif [ "$WITH_LM" = "1" ]; then \
        pip install --index-url https://download.pytorch.org/whl/cpu torch; \
    fi \
    && if [ "$WITH_LM" = "1" ]; then \
        pip install -r requirements-lm.txt; \
    fi

# Код, веб-интерфейс, обученные модели (JSON; *.pt исключены в .dockerignore) и примеры
COPY src/ ./src/
COPY cli.py evaluate.py app.py README.md ./
COPY static/ ./static/
COPY templates/ ./templates/
COPY models/ ./models/
COPY samples/ ./samples/

# Запуск от непривилегированного пользователя.
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home app \
    && mkdir -p /out && chown app:app /out
USER app

EXPOSE 5000

ENTRYPOINT ["python", "cli.py"]
CMD ["--help"]
