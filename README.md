# Команды проекта

## Файлы Excel

Для расчётов использую исходный журнал ставок и аналитическую книгу со сценариями.

```powershell
$journal = "C:/data/Журнал спортивных ставок.xlsx"
$analysis = "C:/data/Анализ моделей и спортивной линии.xlsx"
```

## Оценка моделей

Обучаю модели на журнале ставок и сравниваю их результаты.

```powershell
python -m sports_recs evaluate --input $journal --trees --analysis-models --seed 42 --output outputs/recheck/models
```

## Разбор запроса R-20-2-3

Воспроизвожу выдачу для запроса и проверяю, как она меняется при обновлении спортивной линии.

```powershell
python -m sports_recs replay-line --input $journal --model-report outputs/recheck/models/report.json --request-id R-20-2-3 --output outputs/recheck/line
python -m sports_recs check-line --input $journal --scenario-workbook $analysis --request-id R-20-2-3 --output outputs/recheck/line-checks.json
```

## Недельный эксперимент

Сравниваю модели на трёх смоделированных неделях.

```powershell
python -m sports_recs study --analysis-models --weeks 3 --seed 42 --output outputs/recheck/weekly
```

## Итоговый расчёт

Формирую итоговый отчёт эксперимента на исходном журнале.

```powershell
python -m sports_recs.final_experiment --input $journal --output outputs/recheck/experiment.json
```

## Тесты

Проверяю работу прототипа.

```powershell
python -m unittest discover -s tests
```
