# Рекомендации спортивных событий

Прототип рекомендательной системы для спортивных событий. Python-программа восстанавливает список матчей, доступных в момент запроса, и выбирает пять с наибольшим баллом. Для сравнения моделей используются реальные календари матчей и смоделированные запросы и ставки.

Для запуска нужен Python 3.11 или новее. Для чтения Excel установите openpyxl.

## Итоговые материалы

- Выпускная квалификационная работа в [Word](<outputs/thesis/ВКР — таблицы по образцу.docx>) и [PDF](<outputs/thesis/ВКР — таблицы по образцу.pdf>).
- [Презентация PowerPoint](<outputs/defense/Защита ВКР — Максим Склянин (автопоказ).pptx>) с автоматической сменой 13 слайдов за 11 минут 15 секунд.
- [Доклад по слайдам](<outputs/defense/Доклад — Максим Склянин (обновлённый).docx>) и [ответы на вопросы комиссии](<outputs/defense/Вопросы комиссии — Максим Склянин.docx>).

## Сравнение моделей и отчёт

```console
python -m sports_recs evaluate --output outputs/project-vkr --scenario context --trees
python -m sports_recs evaluate --output outputs/project-vkr-control --scenario no-context --trees
python -m sports_recs study --analysis-models --output outputs/vkr-analysis/weekly --weeks 3
```

Команда печатает таблицу Hit Rate@5, MRR@5 и охвата событий. В указанном каталоге она сохраняет `report.md` для чтения и `report.json` с параметрами, весами, результатами и примером выдачи. Повторный запуск в том же каталоге обновляет оба файла. Параметр `--seed` задаёт генератор случайных чисел, `--bootstrap` — число повторов бутстрэпа, `--window-minutes` — максимальное окно наблюдения после запроса.

В [недельном сравнении](outputs/vkr-analysis/weekly/report.md) линейная модель, бустинг, байесовское сглаживание, модель двух горизонтов, Softmax и факторизационная машина проверены на трёх неделях при отсутствующей, слабой и сильной зависимости выбора от контекста. Базовая выдача следует записанному порядку линии, если он покрывает всех кандидатов запроса. Иначе используется число подтверждённых ставок за предшествующие сутки. Для оценки реального поведения нужна разрешённая обезличенная выгрузка.

```console
python -m sports_recs study --input bookmaker-log.json --analysis-models --output outputs/operator-evaluation --weeks 3
python -m sports_recs inspect-requests --input bookmaker-log.json --request-id request-1 --output request-audit.json
```

Формат выгрузки и методика — в [документации эксперимента](docs/experiment.md).

## Журнал ставок в Excel

В [книге журнала](outputs/01a28081-3298-7480-8c7a-c5ed31b0d31b/Журнал%20спортивных%20ставок.xlsx) записано 469 смоделированных ставок на реальные спортивные события марта 2026 года. ФИО, коэффициенты, суммы и запросы сгенерированы. Расчёт ставок опирается на опубликованные счета, ссылки приведены в книге. Для сбора своих данных используйте копию книги, очистите введённые строки на листах «Ставки», «Линия» и «Запросы», сохраните формулы выплаты и итога, обновите границы наблюдения и очистите поле происхождения на листе «Настройки».

Для эксперимента также заполните листы «Линия», «Запросы» и «Настройки». Команда использует ID клиентов и событий, даты и признаки сессии. ФИО, коэффициенты и суммы не входят в признаки, модели и отчёты.

```powershell
python -m pip install openpyxl
$journal = "outputs/01a28081-3298-7480-8c7a-c5ed31b0d31b/Журнал спортивных ставок.xlsx"
python -m sports_recs evaluate --input $journal --trees --analysis-models --output outputs/vkr-analysis/models
python -m sports_recs replay-line --input $journal --model-report outputs/vkr-analysis/models/report.json --request-id R-20-2-3 --output outputs/vkr-analysis/line
```

[Отчёт по книге](outputs/vkr-analysis/models/report.md) рассчитан по 15 запросам от трёх профилей. В [аналитической копии Excel](outputs/vkr-analysis/Анализ%20моделей%20и%20спортивной%20линии.xlsx) есть рабочие формулы и данные сравнения. Жёлтые строки листа «Линия» содержат пять смоделированных версий. Лист «Проверки линии» показывает границу старта, задержку получения версии и ограничение доступа для клиента. [Отчёт о линии](outputs/vkr-analysis/line/report.md).

Чтобы воспроизвести сценарий по версиям, сохранённым в копии книги, добавьте к команде `replay-line` аргумент `--scenario-workbook "outputs/vkr-analysis/Анализ моделей и спортивной линии.xlsx"`. Для обучения и оценки используйте исходный журнал.

Иллюстрации для текста ВКР — [сравнение моделей](outputs/vkr-analysis/model-summary.png), [рабочие формулы](outputs/vkr-analysis/formula-sample.png), [вес контекста и место цели](outputs/vkr-analysis/context-sensitivity.png) и [пошаговая проверка линии](outputs/vkr-analysis/line-scenarios.png).

## Повторные прогоны и таблицы главы

Листы «Повторы Excel» и «Недельные повторы» содержат агрегаты и результаты отдельных прогонов. Пять запусков на Excel используют одни и те же 15 тестовых запросов. В недельной симуляции каждый seed задаёт новый журнал с тремя уровнями зависимости выбора от контекста и тремя последовательными тестовыми неделями. Сводные метрики и детали методики собраны в [таблицах экспериментальной главы](outputs/vkr-analysis/repeated/Таблицы%20экспериментальной%20главы.md).

```powershell
$analysis = "outputs/vkr-analysis/Анализ моделей и спортивной линии.xlsx"
$reports = "outputs/vkr-analysis/repeated"
python -m sports_recs check-line --input $journal --scenario-workbook $analysis --request-id R-20-2-3 --output "$reports/line-checks.json"
foreach ($seed in 7, 21, 42, 73, 137) {
    python -m sports_recs evaluate --input $journal --trees --analysis-models --seed $seed --output "$reports/runs/excel-$seed"
}
foreach ($seed in 7, 42, 137) {
    python -m sports_recs study --analysis-models --weeks 3 --seed $seed --output "$reports/runs/weekly-$seed"
}
python -m sports_recs.chapter_tables --runs "$reports/runs" --line-checks "$reports/line-checks.json" --output $reports
```

## Финальная оценка

[Экспериментальная глава](outputs/vkr-analysis/final/Экспериментальная%20глава.md) объединяет основные результаты, разбор одного запроса и выводы. Листы «Задержка линии» и «Адаптивный контекст» в аналитической книге содержат расчёты стресс-теста и влияние веса сессии. Полные таблицы повторных прогонов служат приложением. Исходный журнал используется для оценки, аналитическая копия содержит результаты и контрольные сценарии.

```powershell
python -m sports_recs.final_experiment --input $journal --output outputs/vkr-analysis/final/experiment.json
```

Для внешней проверки протокол принимает обезличенный Excel или JSON с идентификаторами, запросами, подтверждёнными ставками и историческими версиями линии. Порядок показа передаётся при наличии. Результаты эксперимента опираются на смоделированные запросы и ставки. Выгрузка оператора отсутствует.

## Проверки

```console
python -m unittest discover -s tests
```
