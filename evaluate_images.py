import argparse
import json
import random
from pathlib import Path
from io import BytesIO

import pandas as pd
from PIL import Image
from datasets import load_dataset
from remotezip import RemoteZip

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from src.image_analyzer import (
    detect_ai_image,
    get_ai_score,
    check_compression,
    check_frequency,
    check_noise
)


#загрузка изображений Defactify
def load_defactify(n):
    dataset = load_dataset(
        "Rajarshi-Roy-research/Defactify_Image_Dataset",
        split="test",
        streaming=True
    )

    dataset = dataset.shuffle(seed=42, buffer_size=100)

    counts = {0: 0, 1: 0}

    for row in dataset:
        label = int(row["Label_A"])

        if label not in counts or counts[label] >= n // 2:
            continue

        counts[label] += 1

        yield row["Image"], label

        if sum(counts.values()) == n:
            break


#загрузка изображений NTIRE
def load_ntire(n):
    url = (
        "https://huggingface.co/datasets/"
        "deepfakesMSU/NTIRE-RobustAIGenDetection-train/"
        "resolve/main/shard_0.zip"
    )

    with RemoteZip(url) as archive:
        names = archive.namelist()

        csv_name = next(
            name for name in names
            if name.endswith("/labels.csv")
            or name == "labels.csv"
        )

        labels = pd.read_csv(
            BytesIO(archive.read(csv_name))
        )

        #выбираем одинаковое количество двух классов
        selected = pd.concat([
            labels[labels["label"] == 0].sample(
                n=n // 2, random_state=42
            ),
            labels[labels["label"] == 1].sample(
                n=n // 2, random_state=42
            )
        ])

        #сопоставляем названия изображений с путями
        image_paths = {
            Path(name).name: name
            for name in names
            if name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        }

        for _, row in selected.iterrows():
            name = Path(row["image_name"]).name
            raw = archive.read(image_paths[name])

            image = Image.open(BytesIO(raw))
            image.load()

            yield image, int(row["label"])


#расчёт метрик качества
def calculate_metrics(labels, scores):
    predictions = [
        int(score >= 0.5)
        for score in scores
    ]

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                labels, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(labels, scores)
        ),
        "fpr": float(fp / (fp + tn)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn)
    }


#тестирование детектора
def evaluate(name, loader, n):
    results = []
    labels = []
    scores = []

    for i, (image, label) in enumerate(loader(n), 1):

        #проверка нейросетью
        score = get_ai_score(
            detect_ai_image(image)
        )

        if score is None:
            raise ValueError("Не получен AI score")

        prediction = int(score >= 0.5)

        labels.append(label)
        scores.append(score)

        #сохраняем все признаки
        results.append({
            "number": i,
            "label": label,
            "prediction": prediction,
            "ai_score": score,
            "correct": prediction == label,
            "compression": check_compression(image),
            "frequency": check_frequency(image),
            "noise": check_noise(image)
        })

        print(
            f"[{i}/{n}] "
            f"label={label} "
            f"AI={score:.4f} "
            f"prediction={prediction} "
            f"{'OK' if prediction == label else 'ERROR'}",
            flush=True
        )

    if len(labels) != n:
        raise RuntimeError(
            f"Получено {len(labels)} изображений вместо {n}"
        )

    metrics = calculate_metrics(labels, scores)

    #сохранение результатов
    folder = Path("results/image_evaluation") / name
    folder.mkdir(parents=True, exist_ok=True)

    with open(
        folder / "metrics.json", "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    with open(
        folder / "predictions.json", "w", encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print(f"\n===== {name.upper()} =====")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--n", type=int, default=300)

    parser.add_argument(
        "--dataset",
        choices=["defactify", "ntire", "all"],
        default="all"
    )

    args = parser.parse_args()

    if args.n < 2 or args.n % 2 != 0:
        parser.error("--n должно быть положительным чётным числом")

    random.seed(42)

    if args.dataset in ("defactify", "all"):
        evaluate(
            "defactify", load_defactify, args.n
        )

    if args.dataset in ("ntire", "all"):
        evaluate(
            "ntire", load_ntire, args.n
        )


if __name__ == "__main__":
    main()