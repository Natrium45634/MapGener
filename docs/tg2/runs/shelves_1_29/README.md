# Расчёты к ответу 1.29 (`docs/tg2/answer_1_29.md`)

Скрипты читают сохранённый проект (`p.pkl`) или ETOPO и печатают JSON или таблицу.
Запуск из корня репозитория:

```bash
PYTHONPATH=src python docs/tg2/runs/shelves_1_29/<скрипт>.py <аргументы>
```

| Скрипт | Что считает | Данные |
|---|---|---|
| `lakes_by_group.py` | озёра мира №21 по поясам, горам, льду | `w21_1_28_lakes_by_group.json` |
| `polar_lake_balance.py` | баланс крупных озёр 66–90° | `w21_1_28_polar_bodies.txt` |
| `earth_mountain_lakes.py` | горные озёра Земли 27–66°, доля Тибета | в тексте ответа |
| `earth_coast_heights.py` | высоты у берега, 13 регионов ETOPO | `earth_coast_heights.json` |
| `coast_metrics_world.py`, `coast_metrics_saved.py`, `coast_heights_world.py` | меры берега мира | `w21_*_coast.json`, `shelf1_*.txt` |
| `big_bodies.py` | 25 крупнейших тел: уровень над морем, сток, соседство с океаном | `w21_shelf_nosill_big_bodies.txt` |
| `sill_test.py` | сколько «озёр» становятся морем при пороге 0–20 м | `w21_shelf_nosill_sill_test.txt` |
| `sill_small.py` | мир 360×240 `Shelf1` с порогом 0 и 5 м | `shelf1_360x240_sill0_vs_5.jsonl` |
| `band_origin.py` | крупные озёра 50–90° по происхождению, высоте, уклону | `w21_1_29_band_origin.json` |

## Миры

Все миры имеют размер 1000×800 и один код мира — №21 из 1.28.

| Метка в данных | Генератор | Кора | Порог моря |
|---|---|---|---|
| `w21_1_28_*` | 1.28 | 0.50 | 0 м |
| `w21_lakefix_*` | 1.28 + полярное исправление | 0.50 | 0 м |
| `w21_shelf_nosill_*` | 1.29 без правила порога | 0.60 | 0 м |
| `w21_1_29_*` | 1.29 | 0.60 | 5 м |
