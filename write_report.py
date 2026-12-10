import csv
import json
from pathlib import Path


def write_report(root=Path('.')):
    root = Path(root)
    with (root / 'metrics.csv').open() as file:
        rows = list(csv.DictReader(file))
    metrics = {row['model']: row for row in rows}
    info = json.loads((root / 'summary.json').read_text())
    table = '| Модель | R² train | R² test | MSE train | MSE test | ±10% train | ±10% test |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for row in rows:
        table += f"| {row['model']} | {float(row['R2_train']):.4f} | {float(row['R2_test']):.4f} | {float(row['MSE_train']):.0f} | {float(row['MSE_test']):.0f} | {float(row['business_train']):.2%} | {float(row['business_test']):.2%} |\n"
    params = '\n'.join(f"- {name}: {values}, средний R² = {info['cv_scores'][name]:.4f}" for name, values in info['parameters'].items())
    winner = info['best_business_test']
    report = f"""Регрессия стоимости автомобилей
==============================

Что сделано
-----------

Из 6999 строк train удалено 1159 повторов по признакам, осталось 5840 наблюдений. Тестовые 1000 строк сохранены

Убраны единицы измерения, torque удален, пропуски заполнены медианами train. Для CV предобработка обучается внутри каждого фолда

Построены профиль данных, pairplot, карта корреляций и графики цены. Есть дорогие машины и большие пробеги. Мощность связана с объемом двигателя, у старых машин пробег обычно больше

Сравнены LinearRegression, Lasso, ElasticNet и Ridge с категориями. Для подбора параметров использованы 10 фолдов и R². Категории, включая seats, закодированы OneHot с drop='first'

Результаты
----------

{table}
Лучшие параметры по CV:

{params}

Больше всего помогли категории: test R² вырос с 0.5941 до 0.6259. Стандартизация почти ничего не изменила. Самый большой по модулю стандартизованный коэффициент у {info['most_informative']}

Лучшая бизнес-метрика на test у {winner}: {float(metrics[winner]['business_test']):.1%} против 22.7% у исходной регрессии. Это доля прогнозов с ошибкой не более 10% от реальной цены

Для приложения выбрана {info['selected_model']} по среднему CV R² = {info['cv_r2']:.4f}, тест не использовался для выбора модели

Ограничения
-----------

Точно оценить каждую машину не получилось, простая линейная модель не учитывает все зависимости. Марка и модель удалены по условию. Бывают отрицательные прогнозы, особенно осторожно стоит оценивать редкие и дорогие машины

В model.pickle сохранена модель со всей предобработкой. После загрузки прогнозы на пяти тестовых строках совпали с исходными

Оценка приложения
-----------------

Одну машину удобно вводить через форму, несколько - загружать CSV. Есть пример файла и скачивание результата. Отдельно удобство на пользователях не проверялось

Распределение логарифма цены и карта корреляций читаются хорошо. На графике мощности и цены мешают дорогие выбросы, а коэффициенты разных типов признаков сложно сравнивать

Данные не отражают текущий рынок, диапазон возможной ошибки не показан. Дальше стоит добавить интервалы прогноза и предупреждения для необычных входных данных

Публикация
----------

[Открыть приложение](https://wwwaysgerberg-car-price.streamlit.app/)

Запуск
------

Используйте Python 3.11 и выполните из папки проекта:

```bash
python -m pip install -r requirements.txt
python run_notebook.py
streamlit run app.py
```

Ноутбук можно запускать сверху вниз в Jupyter или отдельно в Colab, зависимости и недостающие CSV загружаются из его ячеек

Состав проекта
--------------

- HW1_Regression_completed.ipynb - эксперименты и ответы
- model.pickle - модель и предобработка
- app.py и preprocessing.py - приложение и обработка входных данных
- metrics.csv, coefficients.csv, summary.json - результаты
- profiling_report.html - отчет EDA
- data/ - исходные данные
- eda_data.csv и example_input.csv - данные графиков и пример входа
- requirements.txt - зависимости
- run_notebook.py и write_report.py - запуск и создание отчета
"""
    (root / 'README.md').write_text(report, encoding='utf-8')

if __name__ == '__main__':
    write_report()
