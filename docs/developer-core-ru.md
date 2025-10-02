---
title: "Core слой"
last_reviewed: "2025-09-29"
owner: "Core Infrastructure Crew"
sources:
  - Project_Architecture_Blueprint.md
  - Project_Folders_Structure_Blueprint.md
menu_item: developer-core
menu_reference: docs/menu.json
diagram_owner: "Core Infrastructure Crew"
---

# Core слой

## Назначение слоя

Core слой обеспечивает кросс-секционные сервисы приложения: настройки, структурированное логирование, метрики, проверку здоровья и вспомогательные утилиты. Модули должны оставаться лёгкими, без импортов тяжёлых ML-зависимостей.

```mermaid
graph LR
    Settings[settings.py] -->|Depends|get_settings()
    Logging[logging.py] -->|structlog| API[API слой]
    Metrics[metrics.py] -->|Prometheus| Exporter[( /metrics )]
    Health[health.py] -->|status| API
```

*Диаграмма актуальна на 2025-09-29. Ответственный: Core Infrastructure Crew.*

## Ключевые компоненты

- `app/core/settings.py` — Pydantic Settings, кэшируемый `@lru_cache` доступ.
- `app/core/logging.py` — JSON-логирование с корреляционными идентификаторами.
- `app/core/metrics.py` — реестр Prometheus, экспорт метрик.
- `app/core/health.py` — реализация liveness/readiness проверок.
- `app/core/tracing.py` (при наличии) — вспомогательные хелперы обёртки над трассировкой.

## Рабочие процессы

1. Добавление конфигурации: расширьте `Settings` в `settings.py`, обновите `.env.example`, задокументируйте переменную в README и тематических разделах.
2. Логирование: используйте `get_logger`/`logger.bind` для контекстов, не инициируйте логгер напрямую в бизнес-логике.
3. Метрики: регистрируйте метрики через `metrics.py`, используйте лейблы `model_id`, `backend`, `status` для стандартных событий.
4. Health-checks: при изменении зависимостей добавляйте проверки в `health.py`, не блокируйте event loop.

## Связанные тесты

- `tests/test_metrics.py`
- `tests/test_logging.py`
- `tests/test_health.py`
- `tests/test_env_example.py`
- `tests/test_predict_logging.py`

## Важные настройки

- `MODEL_STORAGE_PATH`
- `LOG_LEVEL`
- `ENABLE_METRICS`
- `ENABLE_OPENAPI_UI`
- `PORT`, `WORKERS`
- `DEFAULT_MODEL_ID`
