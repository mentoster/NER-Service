---
title: "API слой"
last_reviewed: "2025-09-29"
owner: "API Guild"
sources:
  - Project_Architecture_Blueprint.md
  - README.md
menu_item: developer-api
menu_reference: docs/menu.json
diagram_owner: "API Guild"
---

# API слой

## Назначение слоя

API слой отвечает за создание FastAPI-приложения, регистрацию middleware, проверку входящих данных и делегирование работы рантайму через зависимости. Обработчики не содержат бизнес-логики и остаются тонкими фасадами над сервисами и менеджером рантаймов.

```mermaid
sequenceDiagram
    participant Client as Клиент
    participant API as FastAPI
    participant Auth as Зависимости
    participant Runtime as runtime_manager
    Client->>API: POST /api/predict
    API->>Auth: Валидировать X-API-Key (админ) или пропустить (публичный)
    API->>Runtime: get_active_runtime()
    Runtime-->>API: predict()
    API-->>Client: JSON со списком span-ов
```

*Диаграмма актуальна на 2025-09-29. Ответственный: API Guild.*

## Ключевые компоненты

- `app/api/main.py` — фабрика FastAPI с конфигурацией middleware и жизненного цикла.
- `app/api/routes_public.py` — публичные эндпойнты `/api/predict`, `/health`.
- `app/api/routes_admin.py` — защищённые эндпойнты управления моделями и логами.
- `app/api/auth.py` — зависимости для API-ключей и сессий.
- `app/api/schemas.py` — Pydantic v2-схемы запросов и ответов.
- `app/api/middleware_errors.py` — сопоставление доменных ошибок HTTP-ответам.

## Рабочие процессы

1. Обновление роутов: добавьте схему в `schemas.py`, зарегистрируйте маршрут в соответствующем файле и подключите роутер в `main.py`.
2. Проверка аутентификации: используйте зависимости `require_admin_api_key` и `require_admin_session` вместо ручной проверки заголовков.
3. Расширение middleware: создайте отдельный модуль, подключите через `app.add_middleware`, убедитесь в тестировании побочных эффектов.
4. Интеграция с рантаймом: используйте только `runtime_manager.get_active_runtime()` и не импортируйте конкретные реализации рантаймов напрямую.

## Связанные тесты

- `tests/test_public_api.py`
- `tests/test_admin_models.py`
- `tests/test_admin_logs.py`
- `tests/test_openapi.py`
- `tests/test_errors_middleware.py`
- `tests/test_cors.py`

## Важные настройки

- `PREDICT_TIMEOUT_MS` — максимальное время ожидания ответа рантайма.
- `ADMIN_API_KEY` — ключ для админских эндпойнтов (`X-API-Key`).
- `ENABLE_OPENAPI_UI` — управление доступностью `/docs`.
- `LOG_LEVEL` — уровень логирования FastAPI-приложения.
- `DEFAULT_MODEL_ID` — модель для активации при запуске (обрабатывается в lifespan).
