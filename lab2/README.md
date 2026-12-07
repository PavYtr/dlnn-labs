# Лабораторная работа 2. CNN и остаточные соединения

Выполненный `lab2.ipynb` содержит разбиение Fashion-MNIST, проверки архитектур,
шесть запусков A–F, таблицы, графики, выводы и итоговую оценку test.

## Запуск

Из папки `lab2`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Откройте `lab2.ipynb` в VS Code или Jupyter, выберите это окружение и выполните
**Restart Kernel → Run All**. Данные автоматически скачиваются из
[официального репозитория Zalando](https://github.com/zalandoresearch/fashion-mnist)
в `data/`, которая исключена из Git. Для первого запуска нужен интернет.

Проверено: Python 3.13.7, PyTorch 2.15.0, torchvision 0.29.2.
Все A–F: CPU, float32, один поток PyTorch, детерминированные операции.
Seed разбиения — 11; seed каждого запуска и отдельного генератора DataLoader — 29.
Train/validation: 5000/1000 объектов, по 500/100 объектов каждого класса.
Обучение: 8 эпох, batch size 64, Adam(lr=0.001), CrossEntropyLoss.

Выбрана **C: CNN с BatchNorm без аугментации, эпоха 7**.
Validation: loss **0.408540**, accuracy **85.5%**.
Единственная итоговая оценка на 10 000 test: loss **0.398244**, accuracy **86.6%**.

## Оценка сохранённой модели без обучения

```bash
python evaluate.py
```

Конфигурация читается из `results/selection.json`, полный `state_dict` — из
`final_model.pt`. Веса загружаются на CPU через `map_location="cpu"`.
Скрипт оценивает все 10 000 тестовых изображений с `eval()` и без градиентов.

## Файлы

- `models.py` — точные архитектуры A–F и собственный residual-блок.
- `evaluate.py` — загрузка данных и итоговой модели, расчёт loss и accuracy.
- `final_model.pt` — полный `state_dict` только выбранной модели.
- `results/summary.csv` — параметры, выбранная эпоха и validation-метрики A–F.
- `results/history.csv` — training loss, validation loss и accuracy всех 48 эпох.
- `results/split.csv`, `architecture_checks.csv`, `shapes.csv`, `checks.json` — проверки.
- `results/selection.json`, `test_metrics.json` — выбор модели, окружение и итоговый test.
- `figures/` — примеры аугментации и три графика обучения; также встроены в ноутбук.

Повторный Run All воспроизводит эксперименты и перезаписывает результаты в этой папке.
