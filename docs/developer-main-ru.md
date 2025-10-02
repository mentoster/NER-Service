---
title: "Главный обзор разработческой документации"
last_reviewed: "2025-09-29"
owner: "Команда платформы NER"
sources:
  - Project_Architecture_Blueprint.md
  - Project_Folders_Structure_Blueprint.md
  - README.md
menu_item: developer-main
menu_reference: docs/menu.json
---

# Документация для разработчиков (RU)

> Последняя ревизия: 2025-09-29 • Ответственный: Команда платформы NER

## Обзор

Сервис Hackathon NER реализует многоуровневую архитектуру с горячей заменой моделей и двойными рантаймами (ONNX и HuggingFace). Этот документ консолидирует ключевые сведения для внутренней команды разработки: структуру каталогов, процессы обновления документации и ссылки на специализированные разделы. Основные источники — архитектурные blueprints проекта и README.

```mermaid
graph TD
    A[Клиентские приложения] -->|HTTP JSON| B[API слой]
    B --> C[Core инфраструктура]
    C --> D[Model runtime]
    D --> E[Services]
    D --> F[Модельное хранилище]
    C --> G[Метрики/Логи]
    E -->|Batch/Админ| B
```

## Меню

- [API слой](developer-api-ru.html)
- [Core слой](developer-core-ru.html)
- [Модельный слой](developer-model-ru.html)
- [Сервисный слой](developer-services-ru.html)
- [pdoc-справочник модулей](reference/index.html)

## Регламент поддержки документации

1. Синхронизируйте архитектурные источники (`Project_Architecture_Blueprint.md`, `Project_Folders_Structure_Blueprint.md`, README).
2. Обновите вручную Markdown-файлы: этот обзор и тематические подсекции. Проверьте наличие разделов «Назначение слоя», «Ключевые компоненты», «Рабочие процессы», «Связанные тесты», «Важные настройки» там, где применимо.
3. Выполните генерацию справочника: `make docs-ru-ref`. Цель создаст `docs/reference/`, отчёт `_missing_docstrings.md` и JSON `docs/reference/report.json`, а также добавит запись в `docs/generation.log`.
4. Проверьте HTML-индекс `docs/index.html`, обновите раздел «Разработческая документация», убедитесь в наличии комментария `<!-- обновлено YYYY-MM-DD Автор -->`.
5. Запустите тесты документации: `pytest tests/docs/test_developer_docs.py -v`.
6. Зафиксируйте изменения в репозитории и согласуйте ревизию с ответственным лицом.

## Заметка об актуальности

- Этот документ обновлялся 2025-09-29.
- Следующая ревизия: не позднее следующего релиза модели.
- Если диаграмма утратит актуальность, отметьте это в разделе «Меню» и назначьте ответственного.

## Источники

- `Project_Architecture_Blueprint.md`
- `Project_Folders_Structure_Blueprint.md`
- `README.md`
- Makefile (`docs-ru-ref`)
