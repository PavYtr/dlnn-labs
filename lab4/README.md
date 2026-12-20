# Лабораторная № 4. Адаптация DeiT-Tiny на Fashion-MNIST

[Отчёт с результатами](report.md) · [Код](lab4.py) · [Журнал эпох](results/epochs.csv)

## Запуск

Выполните из папки `lab4` с Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lab4.py
```

Скрипт читает Fashion-MNIST из `../lab2/data`. Если данных нет, он скачивает их в
`lab4/data`. Там же кэшируются [веса DeiT-Tiny/16, ImageNet-1k, ревизия 457c7ae](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/blob/457c7aea80b608b44786bd3193556c727028bd6d/pytorch_model.bin).
Для первой загрузки нужен интернет.

Повторный запуск обучает модели заново и заменяет файлы в `results/`.
Отчёт относится к сохранённому запуску.

| Файл в `results/` | Содержимое |
|---|---|
| `indices.json` | Индексы с нуля в порядке отбора, сгруппированные по исходным частям Fashion-MNIST |
| `checks.json` | Формы, максимальные абсолютные разности для CLS, градиенты и изменившиеся тензоры |
| `epochs.csv` | Метрики train и validation, число верных ответов и время обучения каждой эпохи |
| `A.pt`, `B.pt`, `C.pt` | Полные `state_dict` трёх моделей с лучшей validation accuracy |
| `results.json` | Выбранные эпохи, точность, число параметров и время за пять эпох |

## Загрузка выбранной модели без обучения

```python
import timm
import torch

model = timm.create_model("deit_tiny_patch16_224", num_classes=10)
model.load_state_dict(torch.load("results/B.pt", map_location="cpu", weights_only=True))
model.eval()
```
