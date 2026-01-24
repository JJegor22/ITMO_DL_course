# [AITH DL Competition - Tabular data](https://www.kaggle.com/competitions/aith-dl-competition-tabular-data-2025-2/leaderboard)
## Соревнование с задачей бинарной классификации - прогнозирование статуса курильщика (курит человек или нет).

- submission (24).csv - решение загруженное на kaggle.
- train_tabular.ipynb - ноутбук с решением.

# Обработка данных
Было принято решение использовать RobustScaler (лучше справляется с выбросами в медицинских данных) и сгенерировать новые признаки:
- bmi = weight(kg) / ((height(cm) / 100) ** 2) (Индекс массы тела)
- waist_height_ratio = waist(cm) / height(cm) (Отношение талии к росту)
- liver_total = AST + ALT + Gtp (Суммарный печеночный индекс)
- pressure_diff = systolic - relaxation (Пульсовое давление)

# Best model
Архитектура:
- Linear(26, 256)
- BatchNorm1d(256)
- SiLU
- ResBlock(256)
- ResBlock(256)
- nn.Linear(256, 64)
- BatchNorm1d(64)
- SiLU()
- Linear(64, 1)
- Sigmoid()

ResBlock - собсвтенная реализация Residual Connection (Skip-connections):
- Linear(size, size)
- BatchNorm1d(size)
- SiLU()
- Dropout(0.2)
- Linear(size, size)
- BatchNorm1d(size),
- SiLU()

Обучение реализовавывалось чеерез кросс-валидацию (StratifiedKFold), AdamW-optimizer, CosineAnnealingWarmRestarts.<br>
Итоговая метрика на открытом лидерборде: *0.88246*<br>
Результаты обучения:
|  | Best Val AUC |
|--------|--------------|
| Fold 0 | 0.87913 |
| Fold 1 | 0.88715 |
| Fold 2 | 0.88542 |
| Fold 3 | 0.88739 |
| Fold 4 | 0.88627 |
