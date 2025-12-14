# Домашнее задание №1
## Создание и обучение MLP

Задание: Создать и обучить бейзлайн и улучшенный MLP на датасете [артефактов вредоносного ПО](https://github.com/pacifikus/itmo_dl_course/blob/master/HW/hw_1/cybersequrity.csv).

- MLP_dr*.zip - логи tensorboard'а модернизированного MLP для каждого из выбранных dropout_rate;
- baseline.zip - логи tensorboard'а бейзлайна;
- best_mlp_dr*.pth - параметры лучшего модернизированного MLP (веса, оптимизатор) для каждого из выбранных dropout_rate;
- best_baseline.pth - параметры лучшего бейзлайна (веса, оптимизатор);
- cybersequrity.csv - датасет;
- hw1.ipynb - ноутбук с кодом задания.

Для бейзлайна была выбрана архитектура:
- Linear(15, 45)
- ReLU
- Linear(45, 1)
- Sigmoid

learning rate = 0.01, optimizer: Adam

Для модернизированного MLP была выбрана архитектура:
- Linear(15, 128)
- ReLU
- Dropout(dropout_rate)
- Linear(128, 128 // 2)
- ReLU
- Dropout(dropout_rate)
- Linear(128 // 2, 1)
- Sigmoid

learning rate = 0.001, optimizer: Adam, dropout_rate=0.3 (оптимизировано greed search'ом). BatchNorm1d не был добавлен, потому что при сохранении оставшихся слоев качество на valid выборке оказывалось хуже, чем с этим слоем.

Все модели обучались на 50 эпохах. Были попытки обучить модели с оптимизатором SGD, но качество оказывалось сильно хуже (на 15 п. п.). Также для модернизированного MLP был выбран lr=0.001, поскольку при lr=0.01 качество оказывалось хуже.

В качестве целевой метрики была выбрана F1. Результаты на тестовой выборке:
- Baseline: 80.04%
- Modern MLP: 82.18%
