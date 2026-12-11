from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List


DEFAULT_ALERTS_PATH = Path("data/alerts_log.json")


def load_alerts(alerts_path: Path = DEFAULT_ALERTS_PATH) -> List[Dict[str, str]]:
    """
    Загружает журнал зафиксированных экологических угроз из JSON-файла
    в порядке от новых событий к старым.

    Args:
        alerts_path: Путь к файлу журнала оповещений.

    Returns:
        Список словарей с описанием зафиксированных инцидентов.
    """
    if not alerts_path.exists():
        return []

    try:
        raw = alerts_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        return list(reversed(data)) if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def create_alert(
    source: str,
    category: str,
    severity: str,
    message: str,
    alerts_path: Path = DEFAULT_ALERTS_PATH,
) -> Dict[str, str]:
    """
    Автоматически регистрирует новое критическое событие в JSON-журнале.

    Args:
        source: Источник сигнала (например, 'Спутниковый снимок (ViT)').
        category: Тип выявленного объекта или угрозы.
        severity: Уровень критичности ('WARNING' или 'CRITICAL').
        message: Подробное текстовое описание инцидента.
        alerts_path: Путь к файлу для сохранения лога.

    Returns:
        Словарь созданного оповещения.
    """
    alerts_path.parent.mkdir(parents=True, exist_ok=True)

    existing: List[Dict[str, str]] = []
    if alerts_path.exists():
        try:
            raw = alerts_path.read_text(encoding="utf-8").strip()
            if raw:
                existing = json.loads(raw)
        except (json.JSONDecodeError, OSError):
            existing = []

    record: Dict[str, str] = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "category": category,
        "severity": severity,
        "message": message,
    }

    existing.append(record)
    alerts_path.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return record


def clear_alerts(alerts_path: Path = DEFAULT_ALERTS_PATH) -> None:
    """Очищает файл журнала оповещений."""
    if alerts_path.exists():
        alerts_path.write_text("[]", encoding="utf-8")