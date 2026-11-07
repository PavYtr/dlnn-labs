# Лабораторная работа 1.

## Установка и запуск

Python 3.13.7. Использованное устройство: **cpu**, один поток PyTorch.
Выполните команды из папки `lab1`:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Откройте `lab1.ipynb` в Jupyter или VS Code, выберите созданное окружение
и выполните **Restart Kernel → Run All**. Ноутбук воспроизводит все 12 запусков,
выбор модели по validation loss, оценку test, таблицы и графики.

## Конфигурации

| Код | Скрытых слоёв | Активация | Инициализация скрытых | Оптимизатор | LR |
|---|---:|---|---|---|---:|
| A | 6 | Sigmoid | Xavier normal, gain=1 | Adam | 0.003 |
| B | 6 | Tanh | Xavier normal, gain=1 | Adam | 0.003 |
| C | 6 | ReLU | Xavier normal, gain=1 | Adam | 0.003 |
| D | 6 | ReLU | He normal, fan_in | Adam | 0.003 |
| E | 6 | ReLU | He normal, fan_in | SGD, momentum=0 | 0.05 |
| F | 1 | ReLU | He normal, fan_in | Adam | 0.003 |

Ширина скрытых слоёв — 32, seeds — 11 и 29, 100 эпох, batch size — 128.

## Файлы

- `lab1.ipynb` — выполненный ноутбук с реализацией и результатами.
- `report.pdf` — отчёт по заданиям 1–5 с таблицами, графиками и выводами.
- `requirements.txt` — версии библиотек.

При запуске создаются:
- `results/metrics.csv` — train/validation loss и accuracy всех запусков за эпохи 0–100.
- `results/gradients.csv` — нормы градиентов A/C/D, оба seed, эпохи 0/20/100.
- `results/final_metrics.csv` — сравнительная таблица эпохи 100.
- `results/mean_validation_loss.csv` — средний validation loss по двум seed.
- `results/test_metrics.json` — выбранные конфигурация и seed, итоговые test loss и accuracy.
- `figures/01_train_scatter.png` — исходные объекты train.
- `figures/02_validation_loss_seed11.png` — validation loss A–F.
- `figures/03_validation_accuracy_seed11.png` — validation accuracy A–F.
- `figures/04_gradient_norms_seed11.png` — нормы градиентов A/C/D.
- `figures/05_selected_model_loss.png` — train/validation loss выбранного запуска.
