---
title: "Модельный слой"
last_reviewed: "2025-09-29"
owner: "Model Platform Team"
sources:
  - Project_Architecture_Blueprint.md
  - Project_Folders_Structure_Blueprint.md
menu_item: developer-model
menu_reference: docs/menu.json
diagram_owner: "Model Platform Team"
---

# Модельный слой

## Назначение слоя

Модельный слой управляет жизненным циклом NER-моделей: загрузкой бандлов, активацией рантаймов, постобработкой предсказаний и fallback-логикой. Все взаимодействия с рантаймами проходят через `runtime_manager`.

```mermaid
graph TD
    Loader[loader.py] -->|validate| Storage[(MODEL_STORAGE_PATH)]
    Loader -->|activate| RuntimeManager[runtime_manager.py]
    RuntimeManager -->|factory| BaseRuntime
    BaseRuntime --> HFRuntime
    BaseRuntime --> OnnxRuntime
    RuntimeManager --> Postprocess[postprocess.py]
    Postprocess --> RegexFallback[regex_fallback.py]
```

*Диаграмма актуальна на 2025-09-29. Ответственный: Model Platform Team.*

## Ключевые компоненты

- `app/model/runtime_manager.py` — оркестрация активации, статус модели, доступ к активному рантайму.
- `app/model/loader.py` — проверка манифеста, распаковка, установка `current` указателя.
- `app/model/runtime.py` — интерфейс `BaseRuntime` и тестовые заглушки.
- `app/model/hf_runtime.py` и `app/model/onnx_runtime.py` — конкретные реализации.
- `app/model/postprocess.py` — конвертация BIO-меток в конечные спаны.
- `app/model/regex_fallback.py` — доп. эвристика для VOLUME/PERCENT.
- `app/model/types.py` — enum `Label`, структуры `TokenLabel`.

## Рабочие процессы

1. Загрузка модели: используйте сервис загрузки, который валидирует `manifest.json`, `labels.json`, распаковывает zip и обновляет `current`.
2. Активация: вызывайте `runtime_manager.activate_model(model_id)`; реализация создаёт фоновые задачи и обновляет состояние.
3. Предсказание: `runtime_manager.get_active_runtime()` возвращает текущий рантайм; вызовите `predict()` с ограничением по таймауту.
4. Постобработка: результаты рантайма переводятся в спаны через `postprocess.token_labels_to_spans`, упорядочены и дополнены regex fallback.
5. Тестирование: используйте `set_runtime_factory()` для внедрения фейковых рантаймов, не создавайте конкретные реализации напрямую.

## Связанные тесты

- `tests/test_runtime_manager.py`
- `tests/test_runtime_abstractions.py`
- `tests/test_hf_runtime.py`
- `tests/test_onnx_runtime.py`
- `tests/test_loader.py`
- `tests/test_postprocess.py`
- `tests/test_regex_fallback.py`
- `tests/test_performance.py`

## Важные настройки

- `MODEL_STORAGE_PATH`
- `DEFAULT_MODEL_ID`
- `PREDICT_TIMEOUT_MS`
- `ENABLE_REGEX_FALLBACK`
- `RUNTIME_BACKEND_PREFERENCE`
