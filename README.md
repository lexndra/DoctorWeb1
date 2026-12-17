# DoctorWeb1 (DW-1): оценка AI-assisted происхождения электронных писем

Студенческий проект НГУ по кейсу компании «Доктор Веб» (ТЗ DW-1 v5).

Прототип аналитического модуля. На вход подаётся письмо EML или каталог писем. На выходе получается JSON:
итоговый индекс AI-генерации, вердикт, вероятности по зонам письма, сгенерированные фрагменты с символьными границами,
оценки изображений и объяснение на русском языке для аналитика SOC.

---

## Содержание
1. [Возможности](#возможности)
2. [Архитектура](#архитектура)
3. [Методы оценки](#методы-оценки)
4. [Датасет DW1](#датасет-dw1)
5. [Метрики качества](#метрики-качества)
6. [Пакетная обработка каталога кейса](#пакетная-обработка-каталога-кейса)
7. [Языковая модель](#языковая-модель)
8. [Внешние бенчмарки](#внешние-бенчмарки)
9. [Ограничения](#ограничения)
10. [Установка и запуск](#установка-и-запуск)
11. [Воспроизведение](#воспроизведение)
12. [Формат JSON](#формат-json)
13. [Структура репозитория](#структура-репозитория)

---

## Возможности

| Требование ТЗ | Реализация |
|---|---|
| 4.1.1 Приём EML и каталога; тема, отправитель, text/plain, text/html, изображения; пропуск повреждённых писем | `src/eml_parser.py`, `cli.py batch` |
| 4.1.1.4 Обработка каталога кейса (1941 письмо) без ошибок | 1941/1941, 0 ошибок |
| 4.1.2 Предобработка: очистка HTML, удаление невидимых символов, нормализация типографики | `src/html_analyzer.py`, `src/text_utils.py` |
| 4.1.2.2 Выборки train/val/test с дедупликацией и без утечек | `src/datagen/build_dataset.py` |
| 4.1.2.3 Генерация датасета: полные письма, частичная правка с символьной разметкой, вариации, контроль качества | `src/datagen/generate.py` |
| 4.1.2.4 Схема разметки | `src/datagen/schema.py`, `data/dataset/v1/schema.json` |
| 4.1.3 Обучение; калибровка порогов на val; модели и параметры в JSON | `src/train_detector.py`, `models/*.json` |
| 4.1.3.4 Метод на языковой модели и комбинированный метод с настраиваемыми весами | `src/detectors/lm_model.py` |
| 4.1.4 Индекс 0..1, вердикт по порогу из настроек, зоны с границами, JSON по письму и по каталогу | `src/pipeline.py` |
| 4.1.4.6 Оценка изображений с учётом в индексе | `src/image_analyzer.py` (`DW1_ENABLE_IMAGES=1`) |
| 4.1.5 Объяснение: зоны, ключевые сигналы, оценки предложений, текст на русском | поле `explanation` |
| 4.1.6 Единый формат JSON с обратной совместимостью | [формат](#формат-json) |
| 4.1.10 Производительность | `results/metrics/performance.json` |
| 4.1.11 Метрики качества | все пороги таблицы 3 выполнены (методы `features` и `combined`) |
| 4.5 Python ≥ 3.11, Linux/Windows/macOS, Docker от непривилегированного пользователя, `.env` | `Dockerfile`, `.env.example` |
| 4.5.2 Защита данных | генерация на локальной LLM; письма кейса хранятся вне репозитория (`data/private/`) |

Дополнительно есть демонстрационный веб-интерфейс (`app.py`).

---

## Архитектура

Конвейер: **разбор → признаки → оценка → объяснение → сериализация**, плюс отдельный контур подготовки данных,
обучения и оценки качества (п. 4.1.12 ТЗ).

```
L0  Источники      EML, каталог, архив кейса · Enron, LLMTrace · локальная LLM (Ollama, OpenAI-совместимый API)
L1  Разбор         src/eml_parser.py (MIME, HTML, изображения) · src/html_analyzer.py (видимый и скрытый текст, ссылки)
                   зоны: тема / приветствие / основной текст / подпись · src/datagen/* (генерация и разбиение датасета)
L2  Признаки       src/detectors/feature_model.py — модель предложений (TF-IDF) и документная модель (стилометрия)
    и модели       src/detectors/lm_model.py      — TNC-DBGC* (mDeBERTa-v3 + BiGRU + CRF), комбинированный метод
                   src/signals.py                 — сигналы маскировки и утечки промпта
                   src/image_analyzer.py          — детектор сгенерированных изображений, EXIF/C2PA, OCR, QR
L3  Результат      src/pipeline.py — индекс, вердикт, зоны с символьными границами, объяснение, JSON
L4  Интерфейсы     cli.py · Python API · Docker · app.py
L5  Оценка         src/evaluation/ — метрики таблицы 3, бутстреп, сценарии маскировки, отчёты JSON/MD/PNG
```

---

## Методы оценки

Все методы имеют общий интерфейс `score(text) → DetectorOutput(prob, sentences, signals, contributions)`
и формируют одинаковый JSON. Метод выбирается переменной `DW1_METHOD` или флагом `--method`.

**`features`** (по умолчанию, CPU). Интерпретируемая модель из двух уровней:
1. Модель предложений: логистическая регрессия на TF-IDF словесных (1–2) и символьных (2–4) n-грамм.
   Оценки предложений используются для локализации фрагментов.
2. Документная модель: логистическая регрессия на 24 признаках. Это агрегаты оценок предложений и стилометрия:
   вариативность длины предложений, лексическое разнообразие, пунктуация, формульные приветствия и концовки,
   шаблонные обороты. Вклад каждого признака (коэффициент × стандартизованное значение) выводится в `feature_contributions`.
   На train оценки предложений считаются out-of-fold (GroupKFold).

Перед извлечением признаков текст нормализуется: NFKC, удаление невидимых символов, унификация кавычек и тире,
замена URL, адресов и цифр на маркеры.

**`lm`.** Пословный тэггер TNC-DBGC* (`src/model.py`), дообученный на LLMTrace (см. [Языковая модель](#языковая-модель)).

**`combined`.** `w_f · p_features + w_lm · p_lm`; веса задаются в `.env` (`DW1_WEIGHT_FEATURES`, `DW1_WEIGHT_LM`).

**Дополнительные сигналы:**
- Утечка промпта: инструкции для LLM в тексте письма («=== Prompt brief ===», «Output only the HTML» и т. п.).
  При обнаружении индекс поднимается минимум до `DW1_PROMPT_LEAK_FLOOR` (0.9).
- Маскировка: скрытые элементы, символы нулевой ширины, подмена ссылок, формы с паролем. Выводится в объяснение
  и JSON, но в индекс не входит, поскольку встречается и в легитимных адаптивных рассылках.
- Изображения (если включены): `index = (1 − w) · p_text + w · max(p_image)`, `w = DW1_WEIGHT_IMAGES`.

**Пороги.** Подбираются на val: общий и отдельно для русского и английского, по правилу «максимум F1 при FPR ≤ 0.20
на человеческих письмах и на рассылках». Язык письма определяется автоматически. Пороги можно задать вручную:
`DW1_THRESHOLD`, `DW1_THRESHOLD_RU`, `DW1_THRESHOLD_EN`; иначе они берутся из `models/calibration.json`.

---

## Датасет DW1

Собирается командами `prepare-data → generate → build-dataset`. Версия `v1`: `data/dataset/v1/`, архив
`data/dataset/dw1_dataset_v1.zip`, контрольные суммы и статистика в `manifest.json`.

| Источник | Описание | Метка |
|---|---|---|
| `enron_aeslc` | деловая переписка Enron, 2000–2002 ([Yale-LILY/aeslc](https://huggingface.co/datasets/Yale-LILY/aeslc)) | человек |
| `enron_newsletters` | внешние рассылки из архива Enron, 2000–2002 ([corbt/enron-emails](https://huggingface.co/datasets/corbt/enron-emails)) | человек (маркетинг) |
| `dw1_generated` | письма `qwen2.5:7b` (локально) на темы писем Enron: полностью сгенерированные, частичные правки (rewrite / insert / append) с символьной разметкой, вариации | ИИ / смешанные |
| `llmtrace_detection` | RU/EN тексты человека, ИИ (≈37 моделей: GPT-4o, o3, GigaChat, YandexGPT, Qwen, Llama-3.3 и др.) и смешанные, с символьной разметкой ([iitolstykh/LLMTrace_detection](https://huggingface.co/datasets/iitolstykh/LLMTrace_detection), Apache-2.0) | человек / ИИ / смешанные |
| `customer_case` | письма из папки `samples_prompt` архива кейса, не более 40 на кампанию; хранятся локально (`data/private/`) | ИИ |

**Схема записи:** `label` (0/1), `label_name` (human/ai/mixed), `generation_method`, `generator_model`, `language`,
`email_type` (corporate/marketing/text), `source`, `ai_zones`, `ai_char_intervals`, `group_id`, `split`.

**Разбиение.** Исходное письмо и его производные имеют общий `group_id` и попадают в одну выборку; письма одной кампании
кейса тоже. Для LLMTrace сохранено авторское разбиение. Дубликаты удаляются точно и по косинусной близости TF-IDF ≥ 0.9.

**Состав v1:**

| Источник | Человек | ИИ | Смешанные | Всего |
|---|---:|---:|---:|---:|
| enron_aeslc | 1 459 | — | — | 1 459 |
| enron_newsletters | 646 | — | — | 646 |
| dw1_generated | — | 389 | 306 | 695 |
| llmtrace_detection | 3 398 | 3 400 | 3 380 | 10 178 |
| customer_case | — | 620 | — | 620 |
| **Итого** | **5 503** | **4 409** | **3 686** | **13 598** |

- Выборки: train 9 529 / val 2 022 / test 2 047. В репозитории 12 978 записей (без писем кейса).
- Языки: en 8 424, ru 5 174. Моделей-генераторов: 38.
- Генерация: 349 полных писем, 306 частичных правок (rewrite 102, insert 97, append 107), 40 вариаций;
  контроль качества отклонил 5% ответов модели. При сборке отбраковано 19 записей и удалено 181 дубликат.

---

## Метрики качества

Команда: `python evaluate.py --methods features`. Результаты: `results/metrics/` (`report.md`, `metrics_features.json`,
`roc_features.png`). Пороги подобраны на val, тест для настройки не используется.

### Метод `features`, полный test (2 047 записей)

| Метрика (таблица 3 ТЗ) | Значение | Требование |
|---|---:|---:|
| ROC-AUC | 0.908 (95% ДИ 0.895–0.920) | ≥ 0.70 |
| F1 на калиброванном пороге (precision 0.883, recall 0.833) | 0.857 | ≥ 0.70 |
| FPR на письмах, написанных человеком | 0.167 | ≤ 0.20 |
| FPR на легитимных рассылках (n = 97) | 0.021 | ≤ 0.20 |
| ROC-AUC: частично сгенерированные против человека | 0.832 | ≥ 0.70 |
| Локализация фрагментов, F1 по символам | 0.718 | ≥ 0.60 |
| Полнота выявления сгенерированных зон | 0.974 | — |
| ROC-AUC при маскировке, минимум по сценариям | 0.895 | — |
| Ширина 95% ДИ ROC-AUC (бутстреп, 1000 итераций) | 0.025 | — |

**Производительность** (таблица 2 ТЗ): ≈ 0.01 с на письмо (требование ≤ 1 с), ≈ 10 с на 1000 писем (≤ 300 с),
обучение и калибровка 57 с на CPU (≤ 600 с).

**Разрезы:**

| Срез | n | ROC-AUC | F1 | FPR |
|---|---:|---:|---:|---:|
| Английский | 1 298 | 0.920 | 0.862 | 0.145 |
| Русский | 749 | 0.875 | 0.849 | 0.216 |
| Enron (человек) против LLM-писем на те же темы | 406 | 0.881 | 0.730 | 0.038 |
| Письма кейса из кампаний, не попавших в train | 144 | — | recall 1.000 | — |

Recall по способу генерации: полностью сгенерированные 0.96, вариации 1.00, ИИ-тексты LLMTrace 0.94,
смешанные тексты LLMTrace 0.73, правка одного предложения: append 0.36, insert 0.15, rewrite 0.00.

### Сравнение методов

Подвыборка test из 600 записей (seed 0); для `features` приведены значения на полном test.

| Метрика | `features` | `lm` | `combined` (0.5 / 0.5) |
|---|---:|---:|---:|
| ROC-AUC | 0.908 | 0.911 | **0.935** |
| F1 | 0.857 | 0.878 | **0.881** |
| FPR (человек) | 0.167 | 0.188 | **0.092** |
| FPR (рассылки) | **0.021** | 0.241 | 0.138 |
| ROC-AUC, частично сгенерированные | 0.832 | 0.850 | **0.870** |
| F1 локализации по символам | 0.718 | **0.838** | 0.824 |
| FPR на русском | 0.216 | 0.224 | **0.119** |
| ROC-AUC при маскировке, минимум | 0.895 | 0.807 | **0.896** |

Отчёты: `results/metrics/`, `results/metrics_lm/`, `results/metrics_combined/`.

`features` используется по умолчанию: модель хранится в репозитории и работает на CPU. Наилучшие показатели у `combined`;
для него нужны `requirements-lm.txt` и веса языковой модели.

**Демо-письма** в `samples/` написаны вручную для демонстрации:

| Письмо | `features` | `combined` |
|---|---|---|
| `ai_phishing_evasion.eml` | 0.54 (порог 0.625) — человек | 0.77 (порог 0.581) — ИИ |
| `legitimate_human.eml` | 0.70 — ИИ | 0.83 — ИИ |

---

## Пакетная обработка каталога кейса

```bash
python cli.py batch --dir data/case/Кейс_1/emails --out-dir results/batch
```

Каталог из 1941 письма обработан без ошибок за 18.7 с (метод `features`). Сводка: `results/batch/summary.json`.
Отчёты по отдельным письмам сохраняются в `results/batch/emails/` и в репозиторий не входят.

| Папка | Писем | Признано ИИ | В т. ч. по утечке промпта |
|---|---:|---:|---:|
| `samples_prompt` | 1 850 | 1 843 | 294 |
| `samples_spam` | 61 | 12 | 2 |
| `samples_gray` | 29 | 1 | 0 |
| корень архива | 1 | 1 | 1 |

620 писем `samples_prompt` входят в обучающую выборку. На письмах из кампаний, не попавших в train, recall равен 1.000 (144 письма).
Для `samples_spam` и `samples_gray` разметки «человек / ИИ» нет.

---

## Языковая модель

TNC-DBGC* — mDeBERTa-v3-base + Dynamic Dropout + BiGRU + CRF (`src/model.py`). Исходная версия обучена на корпусе CoAT
(генераторы ruGPT-3, mT5 и др.). На современных данных её ROC-AUC около 0.5 (наш test: 0.497; LLMTrace_classification: 0.453;
SeqXGPT: 0.450).

**Дообучение** (`kaggle/finetune_llmtrace.ipynb`, Kaggle GPU T4, 76 мин): старт с чекпоинта CoAT, 20 000 документов
LLMTrace_detection (RU + EN), 2 эпохи, порог подобран на validation. Результаты на полном test LLMTrace_detection
(13 588 текстов), `results/lm_kaggle/metrics.json`:

| Метрика | CoAT | После дообучения |
|---|---:|---:|
| ROC-AUC | ≈ 0.45–0.50 | 0.907 (95% ДИ 0.902–0.912) |
| ROC-AUC, русский / английский | — | 0.922 / 0.894 |
| ROC-AUC, смешанные против человека | — | 0.851 |
| F1 / FPR | — | 0.870 / 0.238 |
| F1 локализации по символам, смешанные тексты | — | 0.842 |

**Веса** `tnc_dbgc_llmtrace.pt` (1.1 ГБ): [Google Диск](https://drive.google.com/file/d/1RK0uaD8Cj5EOmpgl_n12RwHSPhU-WU5M/view?usp=sharing).
Файл нужно положить в `models/`, после чего доступны методы `lm` и `combined`. Инструкция по повторному обучению:
[`kaggle/README.md`](kaggle/README.md).

---

## Внешние бенчмарки

Команда: `python run_academic_validation.py --models-dir models --with-lm`. Отчёт:
[`results/academic_validation/ACADEMIC_VALIDATION_REPORT.md`](results/academic_validation/ACADEMIC_VALIDATION_REPORT.md).
Пороги взяты из калибровки на нашем val; выборки случайные (seed 42).

| Бенчмарк | Данные | Метод | n | ROC-AUC [95% ДИ] | F1 | FPR |
|---|---|---|---:|---|---:|---:|
| SeqXGPT | EN; GPT-2/J/Neo, LLaMA, GPT-3 | features | 300 | 0.607 [0.54; 0.67] | 0.447 | 0.180 |
| | | lm | 300 | 0.635 [0.58; 0.69] | 0.534 | 0.153 |
| LLMTrace_classification (test) | RU/EN; современные LLM | features | 400 | 0.894 [0.86; 0.92] | 0.821 | 0.315 |
| | | lm | 400 | 0.956 [0.94; 0.98] | 0.903 | 0.185 |
| Defactify (test) | MS-COCO против SD 2.1 / SDXL / SD3 / DALL-E 3 / Midjourney v6 | image | 300 | 0.595 [0.53; 0.66] | 0.219 | 0.087 |
| NTIRE 2026 (1 шард) | реальные и сгенерированные изображения | image | 300 | 0.715 [0.65; 0.77] | 0.561 | 0.180 |

LLMTrace_classification и LLMTrace_detection (используется в обучении) подготовлены одними авторами, поэтому
пересечение по темам и источникам возможно.

---

## Ограничения

1. Письма людей в датасете относятся к 2000–2002 годам (Enron); ИИ-письма современные. Для оценки влияния этого
   различия приведён срез «одна тема и эпоха» (ROC-AUC 0.881). Размеченных современных легитимных рассылок в датасете нет.
2. Русский язык представлен текстами LLMTrace, а не письмами. FPR на русском выше, чем на английском (0.216 против 0.145);
   для русских писем рекомендуется `combined` (0.119).
3. Правка одного предложения в человеческом письме на уровне документа выявляется плохо (recall 0–0.36).
4. 73% тестовой выборки составляют тексты LLMTrace; разрезы по источникам приведены в `results/metrics/report.md`.
5. Письма кейса сосредоточены в 38 кампаниях; число кампаний в тесте небольшое.
6. `lm` и `combined` оценены на подвыборке из 600 записей.
7. Генерация выполнена одной моделью (qwen2.5:7b); разнообразие генераторов обеспечивает LLMTrace.
8. Устойчивость к маскировке проверена на простых сценариях (символы нулевой ширины, гомоглифы, опечатки, удаление формул).
9. Детектор изображений (`umm-maybe/AI-image-detector`) слабо работает на современных генераторах; анализ изображений
   по умолчанию выключен.

---

## Установка и запуск

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # метод на признаках, CLI, датасет, веб
pip install -r requirements-lm.txt         # языковая модель (torch, transformers)
pip install -r requirements-images.txt     # анализ изображений (OCR, детектор)
cp .env.example .env                       # настройки
```

Обученная модель `features` (`models/feature_model.json`, `models/calibration.json`) входит в репозиторий.

```bash
# одно письмо
python cli.py analyze --eml samples/ai_phishing_evasion.eml --output report.json
python cli.py analyze --text "Коллеги, напоминаю про отчёт до пятницы." --subject "Отчёт"
python cli.py analyze --html email.html --method combined

# каталог: JSON по каждому письму и сводный JSON; --resume продолжает прерванный запуск
python cli.py batch --dir path/to/emails --out-dir results/batch

# веб-интерфейс, http://127.0.0.1:5000
uvicorn app:app --port 5000
```

Python API:
```python
from src.pipeline import EmailAnalysisPipeline
report = EmailAnalysisPipeline().analyze_email("letter.eml")
print(report.overall_ai_index, report.verdict)
print(report.to_json())
```

Docker:
```bash
docker build -t dw1 .
docker run --rm -v "$PWD/samples:/in:ro" -v "$PWD/out:/out" dw1 analyze --eml /in/ai_phishing_evasion.eml --output /out/r.json
docker run --rm -v /path/to/emails:/in:ro -v "$PWD/out:/out" dw1 batch --dir /in --out-dir /out
```
Сборка с языковой моделью и анализом изображений описана в `Dockerfile`.

---

## Воспроизведение

```bash
python cli.py prepare-data                 # загрузка корпусов → data/raw
ollama serve & ollama pull qwen2.5:7b      # локальная LLM
python cli.py generate                     # генерация → data/generated
python cli.py build-dataset --version v1   # проверка, дедупликация, разбиение, архив
python cli.py train                        # обучение и калибровка → models/
python evaluate.py --methods features      # метрики на test → results/metrics/
python -m pytest -q tests                  # тесты
```

Для воспроизводимости сохраняются версия и SHA-256 файлов датасета (`manifest.json`), seed, параметры обучения
(`models/training_params.json`), калибровка (`models/calibration.json`) и отчёты о метриках.

---

## Формат JSON

```json
{
  "file_id": "letter",
  "metadata": {"subject": "...", "sender": "...", "date": "..."},
  "overall_ai_index": 0.83,
  "verdict": "Сгенерировано ИИ (AI-Generated)",
  "threshold": 0.33,
  "ai_zones_detected": ["body"],
  "zones": [
    {"name": "body", "text": "...", "start_char": 42, "end_char": 610, "words_count": 95, "ai_words_count": 61,
     "ai_probability": 0.71, "is_ai": true,
     "ai_spans": [{"text": "...", "start_char": 120, "end_char": 260, "probability": 0.93}]}
  ],
  "images": [{"filename": "banner.png", "ai_probability": 0.12, "is_ai": false, "reasons": [], "has_qr": false}],
  "html_signals": {"hidden_elements_count": 2, "suspicious_links_count": 1, "hidden_texts": ["..."]},
  "evasion_signals": {"zero_width_chars_count": 3, "hidden_text_chars": 83},
  "explanation": "Письмо отнесено к категории «Сгенерировано ИИ»: итоговый индекс 0.83 ...",
  "reasons": ["Зона «основной текст»: вероятность генерации 71% ...", "..."],
  "method": "features",
  "language": "en",
  "text_ai_probability": 0.83,
  "key_signals": {"cv_sent_len": 0.21, "cliche_per_100w": 3.1},
  "feature_contributions": {"sent_p_mean": 1.2},
  "sentence_scores": [{"start_char": 42, "end_char": 118, "probability": 0.35, "text": "..."}],
  "prompt_leakage": [],
  "explanation_threshold": 0.49
}
```

---

## Структура репозитория

```
cli.py                       команды CLI
evaluate.py                  расчёт метрик
run_academic_validation.py   внешние бенчмарки
app.py, static/, templates/  веб-интерфейс
src/pipeline.py              конвейер анализа письма
src/eml_parser.py            разбор EML
src/html_analyzer.py         анализ HTML
src/image_analyzer.py        анализ изображений
src/detectors/               методы оценки (features, lm, combined)
src/datagen/                 источники, генерация, схема, сборка датасета
src/evaluation/              метрики, калибровка, сценарии маскировки, отчёты
src/model.py, src/train.py   архитектура TNC-DBGC* и обучение на CoAT
kaggle/                      ноутбук дообучения языковой модели
models/                      модель features, калибровка, параметры обучения
data/dataset/v1/             датасет (публичная часть) и архив
results/                     метрики, отчёты, пакетный прогон, бенчмарки
tests/                       тесты
```
