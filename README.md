# Команды проекта

Запускайте команды в PowerShell из корня репозитория. Требуется Python 3.11 или новее. Новые отчёты сохраняются в `outputs/recheck`.

## Подготовка

Для команд с Excel установите openpyxl и укажите пути к своим локальным копиям исходного журнала и аналитической книги. Файлы Excel в репозитории отсутствуют. Недельный эксперимент и тесты можно запускать без них.

```powershell
python -m pip install openpyxl
$journal = "C:/data/Журнал спортивных ставок.xlsx"
$analysis = "C:/data/Анализ моделей и спортивной линии.xlsx"
```

## Оценка моделей на журнале Excel

Обучить модели и сохранить результаты сравнения в Markdown и JSON.

```powershell
python -m sports_recs evaluate --input $journal --trees --analysis-models --seed 42 --output outputs/recheck/models
```

## Разбор запроса R-20-2-3

Воспроизвести выдачу по сохранённой модели и проверить изменения спортивной линии по сценариям из аналитической книги.

```powershell
python -m sports_recs replay-line --input $journal --model-report outputs/recheck/models/report.json --request-id R-20-2-3 --output outputs/recheck/line
python -m sports_recs check-line --input $journal --scenario-workbook $analysis --request-id R-20-2-3 --output outputs/recheck/line-checks.json
```

## Недельный эксперимент

Сравнить модели на трёх смоделированных неделях.

```powershell
python -m sports_recs study --analysis-models --weeks 3 --seed 42 --output outputs/recheck/weekly
```

## Итоговый расчёт

Сформировать итоговый отчёт эксперимента на исходном журнале.

```powershell
python -m sports_recs.final_experiment --input $journal --output outputs/recheck/experiment.json
```

## Тесты

Проверить работу прототипа.

```powershell
python -m unittest discover -s tests
```
