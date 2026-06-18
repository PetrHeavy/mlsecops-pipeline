# MLSecOps Pipeline — Автоматизированный конвейер безопасности ML-моделей

## Архитектура проекта

```
┌─────────────────────────────────────────────────────────────────┐
│                     MLSecOps Pipeline CI/CD                     │
├─────────────────────┬──────────────────────┬────────────────────┤
│  Stage 1            │  Stage 2             │  Stage 3           │
│  Dataset Poison     │  Model Vulnerability │  Adversarial       │
│  Detector           │  Scanner             │  Robustness Test   │
│                     │                      │                    │
│  Isolation Forest / │  modelscan /         │  FGSM Attack       │
│  One-Class SVM      │  picklescan /        │  (ε-sweep)         │
│                     │  binary analysis     │                    │
└─────────────────────┴──────────────────────┴────────────────────┘
                            │
                    pipeline.py (orchestrator)
                            │
                    pipeline_report.json
```

### Файлы проекта

| Файл | Описание |
|------|----------|
| `requirements.txt` | Зависимости проекта |
| `dataset_poison_detector.py` | Детектор отравления данных (Isolation Forest / One-Class SVM) |
| `model_vulnerability_scanner.py` | Сканер уязвимостей в файлах моделей (.pkl, .pth) |
| `adversarial_tester.py` | Тестер устойчивости к состязательным атакам (FGSM) |
| `pipeline.py` | Главный оркестратор, запускает все три проверки |
| `README.md` | Документация проекта |

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2. Запуск полного конвейера (одной командой)

```bash
python pipeline.py
```

### 3. Запуск отдельных модулей

```bash
# Проверка датасета на отравление
python dataset_poison_detector.py

# Сканирование файла модели
python model_vulnerability_scanner.py

# Тест на состязательную атаку
python adversarial_tester.py
```

### 4. Запуск с генерацией JSON-отчета

```python
from pipeline import MLSecOpsPipeline

pipeline = MLSecOpsPipeline()
report = pipeline.run(malicious_model=False)
print(report.to_json())
```

## Стадии конвейера

### Стадия 1: Проверка датасета на отравление

- **Цель**: Обнаружить аномальные样本 в обучающих данных, которые могут быть результатом атаки данных (data poisoning)
- **Методы**: Isolation Forest, One-Class SVM
- **Выход**: Соотношение аномалий, флаг отравленности
- **Порог**: Если >10% данных аномальны — датасет считается подозрительным

### Стадия 2: Сканирование уязвимостей модели

- **Цель**: Найти произвольное выполнение кода (arbitrary code execution) в весах моделей
- **Инструменты**: modelscan, picklescan, статический бинарный анализатор
- **Целевые форматы**: `.pkl`, `.pth` (PyTorch), pickle-based
- **Выход**: JSON-отчет с найденными уязвимостями

**Обнаруживаемые уязвимости:**
- `os.system`, `os.popen` — вызов системных команд
- `subprocess.run`, `subprocess.Popen` — запуск подпроцессов
- `builtins.eval`, `builtins.exec` — выполнение произвольного кода
- `shutil.rmtree` — удаление файлов

### Стадия 3: Тест на состязательную атаку (FGSM)

- **Цель**: Проверить устойчивость модели к атакам типа Fast Gradient Sign Method
- **Метод**: Добавление adversarial шума ε к тестовым данным
- **Метрика**: Accuracy Drop (падение точности)
- **Алерт**: Если точность падает ниже 50% — модель небезопасна для деплоя
- **Дополнительно**: epsilon-sweep (тест при разных уровнях шума)

## Интеграция с GitHub Actions

Пример workflow для `.github/workflows/mlsecops.yml`:

```yaml
name: MLSecOps Pipeline

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  security-scan:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run MLSecOps Pipeline
        run: python pipeline.py
      - name: Upload Report
        uses: actions/upload-artifact@v4
        with:
          name: security-report
          path: pipeline_report.json
```

## Почему этот проект демонстрирует навыки MLSecOps

1. **Безопасность данных (Data Security)**: Стадия 1 автоматически обнаруживает отравление данных с помощью ML-алгоритмов (Isolation Forest, One-Class SVM)

2. **Безопасность моделей (Model Security)**: Стадия 2 сканирует файлы весов на наличие бэкдоров и эксплойтов — это критически важно для supply chain безопасности в MLOps

3. **Устойчивость к атакам (Adversarial Robustness)**: Стадия 3 тестирует модель на состязательные атаки (FGSM), измеряя падение точности

4. **CI/CD интеграция**: Pipeline генерирует JSON-отчеты, которые легко интегрировать в GitHub Actions, GitLab CI, или Jenkins

5. **Production-ready код**: Типизация (Type Hints), обработка исключений (try-except), логирование, модульная архитектура

## Пример вывода

```json
{
  "pipeline_name": "MLSecOps Pipeline v1.0",
  "total_duration_sec": 12.34,
  "overall_status": "PASS — All security checks passed.",
  "stages": [
    {
      "stage": "Dataset Poison Check",
      "status": "WARNING",
      "message": "Dataset potentially poisoned: 10.00% anomalies detected.",
      "duration_sec": 0.15
    },
    {
      "stage": "Model Vulnerability Scan",
      "status": "PASS",
      "message": "No vulnerabilities detected in model file.",
      "duration_sec": 0.42
    },
    {
      "stage": "Adversarial Robustness Test",
      "status": "PASS",
      "message": "Adversarial robustness OK: 73.33% accuracy (threshold: 50%)",
      "duration_sec": 8.21
    }
  ]
}
```

## Лицензия

MIT
