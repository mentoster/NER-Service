---
title: "Сервисный слой"
last_reviewed: "2025-09-29"
owner: "Services Taskforce"
sources:
  - Project_Architecture_Blueprint.md
  - Project_Folders_Structure_Blueprint.md
menu_item: developer-services
menu_reference: docs/menu.json
diagram_owner: "Services Taskforce"
---

# Сервисный слой

## Назначение слоя

Сервисный слой инкапсулирует прикладные сценарии, работающие поверх модельного слоя: пакетная обработка, админские операции, интеграции с внешними системами. Здесь размещаются долгоживущие процессы и адаптеры для UI/CLI.

```mermaid
graph LR
    AdminAPI[/Админ API/] --> Submissions[submissions.py]
    Submissions --> RuntimeMgr[runtime_manager]
    Submissions --> Storage[(CSV/ZIP)]
    AdminAPI --> Reports[Логирование/Метрики]
```

*Диаграмма актуальна на 2025-09-29. Ответственный: Services Taskforce.*

## Ключевые компоненты

- `app/services/submissions.py` — обработка CSV-пакетов, вызов рантайма для каждого примера, формирование отчётов.
- `app/services/__init__.py` — экспорт сервисов для DI.
- (Резерв) новые сервисы размещаются здесь с разделением по доменам.

## Рабочие процессы

1. Пакетные загрузки: используйте `process_submission` для чтения CSV, валидации формата и вызова рантайма.
2. Валидация входных данных: перед передачей в рантайм нормализуйте текст и проверяйте ограничения длины.
3. Отчётность: журналируйте результаты через `app/core/logging.py`, публикуйте метрики выполнения при необходимости.
4. Расширение: при добавлении нового сервиса создайте отдельный модуль и тесты, обновите этот документ и меню.

## Связанные тесты

- `tests/test_admin_submission.py`
- `tests/test_admin_predict_logs.py`
- `tests/test_admin_logs.py`
- `tests/test_predict_logging.py`

## Важные настройки

- `ADMIN_API_KEY`
- `MODEL_STORAGE_PATH`
- `MAX_UPLOAD_MB`
- `PREDICT_TIMEOUT_MS`
- `PREDICT_LOGGING_ENABLED`
- `LOG_DIR`
