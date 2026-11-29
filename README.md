# Лабораторная №4. Обезличивание медицинского текста

Учебная цепочка распознаёт восемь типов сущностей на русских синтетических записях. Сравниваются регулярные выражения, SciBERT и RuBERT. Используются символьные позиции Python и схема BIO.

## Запуск

Из корня репозитория в окружении Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-course.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src/core.py
.\.venv\Scripts\python.exe src/evaluate.py --rules-only
.\.venv\Scripts\python.exe src/train.py scibert
.\.venv\Scripts\python.exe src/train.py rubert
.\.venv\Scripts\python.exe src/evaluate.py
```

При первом запуске обучения загружаются публичные веса фиксированных ревизий Hugging Face. Обучение и токенизация выполняются локально. Для модели, скачанной заранее, передайте `--weights ПУТЬ` к файлам выбранной ревизии. При наличии CUDA в PyTorch выбирается GPU, иначе CPU. Локальные прогнозы пишутся в `runs/`. Итоговые таблицы, журналы эпох и галерея записываются в `reports/`.

- [Отчёт](reports/lab04-report.md)
- [Паспорт данных](data/README.md)
- [Паспорт модели](reports/model-card.md)
- [Паспорт угроз](reports/threat-model.md)
- [Ответы к защите](reports/defense.md)

Длинная тестовая запись намеренно проверяет потерю сущностей при усечении до 128 подтокенов. Результаты применимы к созданному синтетическому корпусу. Для реальных медицинских записей нужна отдельная проверка.

