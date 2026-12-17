# DoctorWeb1

DoctorWeb1 оценивает вероятность того, что электронное письмо или текст полностью или частично сгенерированы ИИ. CLI принимает EML, HTML, текст и каталоги писем. Веб-интерфейс принимает файлы EML, HTML, TXT и Markdown. Отчёт JSON содержит итоговый индекс, порог, вердикт, оценки по зонам и символьные границы обнаруженных фрагментов.

## Архитектура

- [Разбор входных данных](src/eml_parser.py) извлекает из EML тему, текст, HTML и изображения из MIME-частей письма. [HTML-анализатор](src/html_analyzer.py) выделяет видимый текст и отдельно передаёт в отчёт скрытый текст и причины скрытия, сведения о ссылках, формах, скриптах и перенаправлениях. HTML обрабатывается без выполнения скриптов.
- [Текстовые детекторы](src/detectors/) оценивают тему и текст. Метод `features` использует TF-IDF и стилометрические признаки. Метод `lm` использует mDeBERTa-v3, BiGRU и CRF для разметки слов. Метод `combined` объединяет обе оценки с настраиваемыми весами.
- [Анализатор изображений](src/image_analyzer.py) по запросу оценивает происхождение изображений, распознаёт текст и QR-коды, извлекает метаданные. Если доступна оценка изображения, конвейер учитывает её в итоговом индексе.
- [Конвейер](src/pipeline.py) применяет пороги из калибровки, формирует объяснение и сериализует отчёт. При отсутствии данных для оценки он возвращает `assessment_status: insufficient_data`.

## Запуск в Docker

Выполните команды из корня репозитория в терминале с POSIX-совместимой оболочкой. Базовый образ содержит модель `features` и работает на CPU.

```bash
docker build -t dw1 .
mkdir -p out
```

Анализ одного письма. Образ уже содержит примеры из `samples/`.

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" dw1 \
  analyze --eml samples/legitimate_human.eml --output /out/report.json
```

Пакетный анализ. Замените `$PWD/samples` на абсолютный путь к каталогу писем. Результаты появятся в `out/summary.json` и `out/emails/`. Флаг `--resume` позволяет продолжить прерванный запуск.

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/samples:/in:ro" -v "$PWD/out:/out" dw1 \
  batch --dir /in --out-dir /out
```

Веб-интерфейс доступен по адресу [http://localhost:5000](http://localhost:5000). Запрос `GET /api/health` показывает настройки и наличие файлов модели.

```bash
docker run --rm -p 127.0.0.1:5000:5000 --entrypoint uvicorn dw1 \
  app:app --host 0.0.0.0 --port 5000
```

### Дополнительные модели

Флаг сборки `WITH_LM=1` добавляет поддержку методов `lm` и `combined`. Флаг `WITH_IMAGES=1` добавляет зависимости для анализа изображений. Используйте нужный флаг или оба сразу.

```bash
docker build -t dw1-full --build-arg WITH_LM=1 --build-arg WITH_IMAGES=1 .
```

Для `lm` и `combined` скачайте [веса языковой модели](https://drive.google.com/file/d/1RK0uaD8Cj5EOmpgl_n12RwHSPhU-WU5M/view?usp=sharing) в `models/tnc_dbgc_llmtrace.pt` и подключите файл к контейнеру. При пустом кэше языковая модель загружает файлы mDeBERTa, а анализатор изображений загружает веса классификатора и OCR.

```bash
docker run --rm \
  -v "$PWD/models/tnc_dbgc_llmtrace.pt:/app/models/tnc_dbgc_llmtrace.pt:ro" dw1-full \
  analyze --method combined --eml samples/legitimate_human.eml
```

Для анализа изображений в CLI добавьте `--images` к команде `analyze` или `batch`. Для CLI и веб-интерфейса также можно передать Docker параметр `-e DW1_ENABLE_IMAGES=1` перед именем образа. Настройки из [`.env.example`](.env.example) можно передавать через `-e` или `--env-file .env`.

## Локальный запуск

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python cli.py analyze --eml samples/legitimate_human.eml --output report.json
uvicorn app:app --host 127.0.0.1 --port 5000
```

Команда `python cli.py analyze --help` показывает параметры EML, HTML и текста. Для дополнительных режимов установите [`requirements-lm.txt`](requirements-lm.txt) или [`requirements-images.txt`](requirements-images.txt). Параметры запуска описаны в [`.env.example`](.env.example).

[Метрики и методика оценки](METRICS.md) · [Манифест датасета DW1 v1](data/dataset/v1/manifest.json) · [Дообучение языковой модели](kaggle/README.md)
