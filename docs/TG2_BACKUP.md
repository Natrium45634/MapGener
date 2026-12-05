# TerraSpan 2.0: резервная копия и откат

TG2 экспериментальный. Сделано так, чтобы рабочий генератор не мог пострадать.

## 1. Что защищает текущий генератор

| Мера | Как проверить |
|---|---|
| Весь TG2 лежит в отдельном пакете `src/hexworld/tg2/`. Конвейер генерации его не импортирует. | Тест `tests/test_tg2.py::test_t22_legacy_pipeline_does_not_import_tg2`: ни один модуль вне `tg2/` не ссылается на него, импорт конвейера не загружает `hexworld.tg2`. |
| `Config`, коды миров и формат сохранений не менялись. Старые миры и коды дают те же карты. | Ни одна строка вне `src/hexworld/tg2/`, `tests/test_tg2.py`, `docs/` не изменена (`git diff 4ee5445 --stat`). |
| Точка до начала TG2 — коммит `4ee5445` (HexWorld 1.18.0, генератор 5.19.0). | `git log --oneline -1 4ee5445` |
| Локальный тег `backup/pre-tg2-1.18.0` на этом коммите. | `git tag -l "backup/*"` |

Отправить тег в GitHub из облачной сессии нельзя: сервер отклоняет теги (HTTP 403).
Если тег нужен в GitHub, выполните на своём компьютере:

```bash
git fetch origin claude/laughing-goldberg-gu0z9w
```

```bash
git tag backup/pre-tg2-1.18.0 4ee5445
```

```bash
git push origin backup/pre-tg2-1.18.0
```

## 2. Как откатиться

Убрать TG2 полностью (генератор от этого не меняется):

```bash
git rm -r src/hexworld/tg2 tests/test_tg2.py
```

Вернуть любой файл к состоянию до TG2:

```bash
git checkout 4ee5445 -- путь/к/файлу
```

Собрать установщик из состояния до TG2: открыть Actions → `windows-installer` → Run
workflow и указать ветку или коммит `4ee5445`.
