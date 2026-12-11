from __future__ import annotations

import argparse

from src.lulc_analyzer import (
    DATASET_ID,
    MODEL_ID,
    SentinelLULCAnalyzer,
    compute_dataset_eda,
    load_eurosat_split,
)


def main() -> None:
    """
    Консольный скрипт для воспроизводимого исследования:
    1. Загрузка открытого датасета EuroSAT (Sentinel-2).
    2. Разведочный анализ (EDA) распределения ландшафтов.
    3. Прогон тестовой подвыборки через предобученный Vision Transformer.
    4. Замер точности (Accuracy, Macro F1) и расчёт Индекса антропогенной нагрузки.
    """
    parser = argparse.ArgumentParser(description="EDA и оценка модели мониторинга Sentinel-2")
    parser.add_argument(
        "--samples",
        type=int,
        default=200,
        help="Сколько тестовых снимков прогнать через модель (макс. 2700).",
    )
    args = parser.parse_args()

    print(f"1. Загрузка открытого датасета '{DATASET_ID}' (сплит test)...")
    test_ds = load_eurosat_split(split="test")
    print(f"   Загружено снимков: {len(test_ds)}")

    print("\n2. Разведочный анализ данных (EDA) по типам земного покрова:")
    eda_df = compute_dataset_eda(test_ds)
    print(eda_df[["class_en", "class_ru", "eco_group", "count", "share_pct"]].to_string(index=False))

    print(f"\n3. Загрузка предобученной модели '{MODEL_ID}'...")
    analyzer = SentinelLULCAnalyzer()

    print(f"4. Прогон {args.samples} снимков через модель...")
    results_df, metrics = analyzer.evaluate_batch(test_ds, num_samples=args.samples)

    print("\n=== РЕЗУЛЬТАТЫ ОЦЕНКИ КАЧЕСТВА И ЭКОЛОГИЧЕСКОГО МОНИТОРИНГА ===")
    print(f"Проверено снимков:             {metrics['num_samples']}")
    print(f"Точность (Accuracy):           {metrics['accuracy_pct']}%")
    print(f"Macro F1-score:                {metrics['macro_f1_pct']}%")
    print(f"Индекс антропогенной нагрузки: {metrics['anthropogenic_pressure_index']} / 100")
    print(f"Выявлено зон техноген. риска:  {metrics['critical_zones_count']}")

    errors = results_df[~results_df["is_correct"]]
    print(f"Ошибок классификации:          {len(errors)}")


if __name__ == "__main__":
    main()