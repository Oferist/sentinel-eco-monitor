from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import pandas as pd
from datasets import Dataset, load_dataset
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import pipeline


DATASET_ID = "cm93/eurosat"
MODEL_ID = "Haifald/vit-eurosat"


@dataclass(frozen=True)
class LandCoverMeta:
    """Экологические метаданные для каждого класса землепользования EuroSAT."""

    ru_name: str
    eco_group: str  # "Природная экосистема", "Сельхоз-нагрузка", "Техногенная нагрузка"
    risk_level: str  # "NORMAL", "WARNING", "CRITICAL"
    anthropogenic_weight: float  # Вес от 0.0 (природа) до 1.0 (промзона/дорога)


# Справочник соответствия 10 классов спутниковых снимков Sentinel-2 (EuroSAT)
LAND_COVER_META: Dict[str, LandCoverMeta] = {
    "Forest": LandCoverMeta(
        ru_name="Лесной массив",
        eco_group="Природная экосистема",
        risk_level="NORMAL",
        anthropogenic_weight=0.0,
    ),
    "River": LandCoverMeta(
        ru_name="Река / водный поток",
        eco_group="Природная экосистема",
        risk_level="NORMAL",
        anthropogenic_weight=0.0,
    ),
    "SeaLake": LandCoverMeta(
        ru_name="Озеро / морская акватория",
        eco_group="Природная экосистема",
        risk_level="NORMAL",
        anthropogenic_weight=0.0,
    ),
    "HerbaceousVegetation": LandCoverMeta(
        ru_name="Естественная растительность / луга",
        eco_group="Природная экосистема",
        risk_level="NORMAL",
        anthropogenic_weight=0.1,
    ),
    "Pasture": LandCoverMeta(
        ru_name="Пастбище",
        eco_group="Сельхоз-нагрузка",
        risk_level="WARNING",
        anthropogenic_weight=0.4,
    ),
    "AnnualCrop": LandCoverMeta(
        ru_name="Сезонные пашни",
        eco_group="Сельхоз-нагрузка",
        risk_level="WARNING",
        anthropogenic_weight=0.5,
    ),
    "PermanentCrop": LandCoverMeta(
        ru_name="Многолетние сельхозкультуры",
        eco_group="Сельхоз-нагрузка",
        risk_level="WARNING",
        anthropogenic_weight=0.5,
    ),
    "Residential": LandCoverMeta(
        ru_name="Жилая застройка",
        eco_group="Техногенная нагрузка",
        risk_level="CRITICAL",
        anthropogenic_weight=0.85,
    ),
    "Highway": LandCoverMeta(
        ru_name="Автомагистраль / дорога",
        eco_group="Техногенная нагрузка",
        risk_level="CRITICAL",
        anthropogenic_weight=0.95,
    ),
    "Industrial": LandCoverMeta(
        ru_name="Промышленная зона",
        eco_group="Техногенная нагрузка",
        risk_level="CRITICAL",
        anthropogenic_weight=1.0,
    ),
}

DEFAULT_META = LandCoverMeta(
    ru_name="Неизвестный класс",
    eco_group="Не определено",
    risk_level="WARNING",
    anthropogenic_weight=0.5,
)


def normalize_label(label: str) -> str:
    """Удаляет лишние пробелы из названия класса для безопасного сопоставления."""
    return label.replace(" ", "").strip()


def load_eurosat_split(split: str = "test") -> Dataset:
    """
    Загружает открытый датасет Sentinel-2 (EuroSAT) из Hugging Face Hub.

    Args:
        split: Срез датасета ('train', 'validation' или 'test').

    Returns:
        Объект datasets.Dataset со снимками и истинными метками.
    """
    return load_dataset(DATASET_ID, split=split)


def compute_dataset_eda(dataset: Dataset) -> pd.DataFrame:
    """
    Выполняет разведочный анализ (EDA) датасета: считает распределение
    классов и экологических групп.

    Args:
        dataset: Загруженный срез датасета EuroSAT.

    Returns:
        Сводная таблица с количеством снимков и долей каждого класса.
    """
    label_feature = dataset.features["label"]
    raw_labels = [label_feature.int2str(idx) for idx in dataset["label"]]
    series = pd.Series(raw_labels, name="class_en")
    counts = series.value_counts().reset_index()
    counts.columns = ["class_en", "count"]

    total = len(dataset)
    counts["share_pct"] = (counts["count"] / total * 100).round(2)
    counts["class_ru"] = counts["class_en"].map(
        lambda x: LAND_COVER_META.get(normalize_label(x), DEFAULT_META).ru_name
    )
    counts["eco_group"] = counts["class_en"].map(
        lambda x: LAND_COVER_META.get(normalize_label(x), DEFAULT_META).eco_group
    )
    counts["risk_level"] = counts["class_en"].map(
        lambda x: LAND_COVER_META.get(normalize_label(x), DEFAULT_META).risk_level
    )
    return counts


class SentinelLULCAnalyzer:
    """Анализатор спутниковых снимков на базе предобученного Vision Transformer."""

    def __init__(self, model_id: str = MODEL_ID) -> None:
        """
        Инициализирует готовую модель классификации спутниковых снимков.

        Args:
            model_id: Идентификатор предобученной модели на Hugging Face Hub.
        """
        self.model_id = model_id
        self.classifier = pipeline(
            task="image-classification",
            model=self.model_id,
        )

    def predict_single(self, image: Image.Image) -> Dict[str, object]:
        """
        Классифицирует один снимок и оценивает антропогенную нагрузку.

        Args:
            image: Изображение (PIL.Image).

        Returns:
            Словарь с лучшим классом, уровнем риска и вероятностями всех классов.
        """
        rgb_image = image.convert("RGB")
        raw_preds: List[Dict[str, object]] = self.classifier(rgb_image, top_k=10)

        formatted: List[Dict[str, object]] = []
        for item in raw_preds:
            en_label = normalize_label(str(item["label"]))
            score = float(item["score"])
            meta = LAND_COVER_META.get(en_label, DEFAULT_META)
            formatted.append(
                {
                    "class_en": en_label,
                    "class_ru": meta.ru_name,
                    "eco_group": meta.eco_group,
                    "risk_level": meta.risk_level,
                    "score": score,
                    "confidence_pct": round(score * 100, 2),
                    "anthropogenic_weight": meta.anthropogenic_weight,
                }
            )

        formatted.sort(key=lambda x: float(x["score"]), reverse=True)
        top = formatted[0]

        return {
            "top_class_en": top["class_en"],
            "top_class_ru": top["class_ru"],
            "eco_group": top["eco_group"],
            "risk_level": top["risk_level"],
            "top_score": float(top["score"]),
            "anthropogenic_weight": float(top["anthropogenic_weight"]),
            "predictions": formatted,
        }

    def evaluate_batch(
        self,
        dataset: Dataset,
        num_samples: int = 100,
        seed: int = 42,
        batch_size: int = 16,
    ) -> Tuple[pd.DataFrame, Dict[str, object]]:
        """
        Прогоняет случайную подвыборку тестового датасета через модель,
        вычисляет метрики качества (Accuracy, Macro F1) и Индекс антропогенной нагрузки.

        Args:
            dataset: Датасет EuroSAT (с колонками 'image' и 'label').
            num_samples: Количество снимков для анализа.
            seed: Зерно случайности для воспроизводимости выборки.
            batch_size: Размер батча для ускорения инференса.

        Returns:
            Кортеж: (DataFrame с результатами по каждому снимку, словарь агрегированных метрик).
        """
        sample_count = min(num_samples, len(dataset))
        subset = dataset.shuffle(seed=seed).select(range(sample_count))

        label_feature = dataset.features["label"]
        images: List[Image.Image] = [row["image"].convert("RGB") for row in subset]
        y_true: List[str] = [normalize_label(label_feature.int2str(row["label"])) for row in subset]

        # Пакетный инференс предобученной моделью
        batch_outputs = self.classifier(images, batch_size=batch_size, top_k=1)

        # Нормализация выхода pipeline на случай batch_size=1 / sample_count=1
        if batch_outputs and isinstance(batch_outputs[0], dict):
            batch_outputs = [batch_outputs]

        records: List[Dict[str, object]] = []
        y_pred: List[str] = []

        for idx, (true_label, pred_list) in enumerate(zip(y_true, batch_outputs)):
            top_pred = pred_list[0]
            pred_label = normalize_label(str(top_pred["label"]))
            confidence = float(top_pred["score"])
            meta = LAND_COVER_META.get(pred_label, DEFAULT_META)

            y_pred.append(pred_label)
            records.append(
                {
                    "sample_id": idx,
                    "true_class_en": true_label,
                    "true_class_ru": LAND_COVER_META.get(true_label, DEFAULT_META).ru_name,
                    "pred_class_en": pred_label,
                    "pred_class_ru": meta.ru_name,
                    "confidence_pct": round(confidence * 100, 2),
                    "is_correct": true_label == pred_label,
                    "eco_group": meta.eco_group,
                    "risk_level": meta.risk_level,
                    "anthropogenic_weight": meta.anthropogenic_weight,
                }
            )

        results_df = pd.DataFrame(records)
        labels_order: Sequence[str] = list(LAND_COVER_META.keys())

        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        cm = confusion_matrix(y_true, y_pred, labels=list(labels_order))

        # Индекс антропогенной нагрузки (от 0% - дикая природа, до 100% - сплошная промзона)
        pressure_index = float(results_df["anthropogenic_weight"].mean() * 100)
        critical_count = int((results_df["risk_level"] == "CRITICAL").sum())

        metrics: Dict[str, object] = {
            "num_samples": sample_count,
            "accuracy_pct": round(acc * 100, 2),
            "macro_f1_pct": round(macro_f1 * 100, 2),
            "anthropogenic_pressure_index": round(pressure_index, 2),
            "critical_zones_count": critical_count,
            "confusion_matrix": cm,
            "labels_order": list(labels_order),
        }
        return results_df, metrics