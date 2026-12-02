<div align="center">

# 🏫 Campus Corpus Sentiment Analysis System

[简体中文](README.md) · **English**

![Status](https://img.shields.io/badge/Status-Archived%20%7C%20%E5%B7%B2%E5%BD%92%E6%A1%A3%20%C2%B7%20%E5%AE%9E%E9%AA%8C%E7%8F%AD%E9%A1%B9%E7%9B%AE-6e7681?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-BERT-EE4C2C?style=flat-square) ![Flask](https://img.shields.io/badge/Flask-Web%20Demo-000000?style=flat-square) ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

**BERT-based campus text three-class sentiment analysis system — 2,128 lines of real campus corpus, 95.30% test accuracy**

</div>

> [!WARNING]
> **Maintenance Status: Archived · 25IFIEC Coursework** — Archived coursework / competition project from the Class of 2025 Smart Creator Experimental Class (25IFIEC), kept read-only for reference. For flagship projects, visit [Fish-under-sea](https://github.com/Fish-under-sea).

---

## 📚 Overview

A campus text sentiment classification system built on a pretrained language model (**BERT**), making **three-class** sentiment judgements on Chinese and English corpus from campus settings: **positive / negative / neutral**.

The project covers a complete machine learning pipeline:

```
Data preparation  →  Model fine-tuning  →  Evaluation  →  Interactive demo
     │                    │                    │                 │
     ▼                    ▼                    ▼                 ▼
Corpus cleaning      BERT fine-tuning     Accuracy /        Command line
Label mapping        Tunable hyperparams  confusion matrix  + web page
Dataset splitting                         Error analysis    Dual-form demo
```

## ✨ Key features

- **Complete workflow** — data preparation → model training → evaluation → interactive demo, all in one command
- **Improved data handling** — smart data splitting and data quality checks
- **Detailed evaluation report** — accuracy, classification report, confusion matrix, and error case analysis
- **Dual-form demo** — command-line interaction plus a Flask web version
- **Flexible configuration** — overridable through both command-line arguments and a configuration file
- **Multiple model options** — `bert` / `qwen` / `simple` modes

## 📊 Measured results (from `results/evaluation_results.json`)

> Every number below is an evaluation artifact already present in the repository and can be reproduced directly; these are not estimates.

| Metric | Value |
|--------|-------|
| **Accuracy** | **95.30%** |
| Test samples | 319 |
| Misclassified samples | 15 (4.70% error rate) |
| Macro-average F1 | 0.9440 |
| Weighted-average F1 | 0.9527 |

**Per-class performance**:

| Class | Precision | Recall | F1-score | Support |
|:-----:|:---------:|:------:|:--------:|:-------:|
| Positive 正面 | 0.9625 | 0.9872 | **0.9747** | 156 |
| Negative 负面 | 0.9500 | 0.9314 | 0.9406 | 102 |
| Neutral 中性 | 0.9322 | 0.9016 | 0.9167 | 61 |

**Confusion matrix** (rows = actual, columns = predicted):

|  | Positive | Negative | Neutral |
|--|:--------:|:--------:|:-------:|
| **Positive** | 55 | 2 | 4 |
| **Negative** | 1 | 154 | 1 |
| **Neutral** | 3 | 4 | 95 |

**⚠️ Typical error cases** (the project keeps real misclassifications so the model's weak spots can be analysed):

| Text | Actual | Predicted | Confidence | Analysis |
|------|:------:|:---------:|:----------:|----------|
| 食堂的麻婆豆腐麻辣鲜香，拌饭吃绝了 | Positive | Negative | 0.93 | "麻辣" (numbing-spicy) is misread as a negative signal |
| 学生活动中心经常有各种展览 | Neutral | Negative | 0.50 | A neutral statement lacks explicit sentiment words |
| 校园里的树木都挂着标明树种的牌子 | Neutral | Positive | 0.50 | Neutral text misread as a positive statement |
| 操场跑道外圈有碎石，容易带进跑道 | Negative | Positive | 0.74 | Descriptive sentences carry weak sentiment polarity |
| 校园里的流浪狗有时会追人，有点吓人 | Negative | Neutral | 0.77 | Negative degree words are not captured effectively |

> The takeaway: **the neutral class is the hardest** (lowest F1, with confusion concentrated on the positive/negative sides), which matches intuition — objective statements lack explicit sentiment words, so the three-class boundary is inherently fuzzy.

## 🗂️ Dataset

| Item | Value |
|------|-------|
| Raw corpus | `datasets/raw/campus_corpus.txt`, **107,441 bytes / 2,128 lines** |
| Valid samples | 2,122 |
| Splitting method | Random split, ratio **7 : 1.5 : 1.5** |
| Training set | 1,485 (positive 270 / negative 742 / neutral 473) |
| Validation set | 318 (positive 59 / negative 154 / neutral 105) |
| Test set | 319 (positive 61 / negative 156 / neutral 102) |
| Label mapping | `positive=0` / `negative=1` / `neutral=2` (see `datasets/labels.json`) |

> **Note the class imbalance**: negative samples (1,052) are about 2.7× the positive samples (390), which is one reason the negative class has a lower recall (0.93).

## 🛠️ Tech stack

| Layer | Implementation |
|-------|----------------|
| Language | Python (3.10 recommended; the repository contains `*.cpython-310.pyc`) |
| Deep learning | PyTorch + Transformers (`bert-base-chinese`) |
| Data processing | pandas · numpy |
| NLP models | `models/bert-base-chinese/` (pretrained) → `models/finetuned/` (fine-tuned) |
| Web demo | Flask (`app/app.py` + `app/templates/index.html`) |
| Environment management | conda |
| Model distribution | Git LFS (`git lfs pull`) |

## 🚀 Running it

### Environment setup

```bash
# Create and activate the environment
conda create -n movies
conda activate movies

# Install dependencies (using the Tsinghua mirror for speed)
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r req.txt

# Pull the actual model files (the repository stores models with Git LFS)
git lfs pull
```

### Running the code

```bash
cd 'D:\your-file-directory\校园语料情感分析{期末大作业}\'

python .\main.py --all      # Run the complete training pipeline
python .\main.py --demo     # Command-line interactive demo
python .\app\app.py         # Web demo
```

### All available arguments (measured from `main.py` argparse)

| Argument | Purpose |
|----------|---------|
| `--prepare-data` | Data preparation and cleaning |
| `--train` | Training (general entry point) |
| `--train-bert` | Explicitly train the BERT model |
| `--train-simple` | Train the lightweight model |
| `--evaluate` | Model evaluation, producing a report |
| `--demo` | Command-line interactive demo |
| `--all` | Full pipeline (prepare → train → evaluate) |
| `--list-config` | Print the current configuration |
| `--fix-env` | Environment repair |
| `--setup-model` | Download/configure the BERT model |
| `--pretrained-model <path>` | Override the pretrained model path |
| `--finetuned-model <path>` | Override the fine-tuned model path |
| `--device {cpu,cuda}` | Specify the compute device |
| `--batch-size <N>` | Batch size |
| `--num-epochs <N>` | Number of training epochs |
| `--max-length <N>` | Maximum sequence length |
| `--model-type {bert,qwen,simple}` | Choose the model type |

## 📁 Project structure

```text
校园情感分析系统/
│
├── 📂 app/                         # Web application
│   ├── 📂 static/                  # Static assets (CSS, JS, images)
│   ├── 📂 templates/index.html     # Main page
│   ├── 📂 configs/model_config.py  # Model configuration
│   └── app.py                      # Flask application entry point
│
├── 📂 cache/                       # huggingface / transformers cache
├── 📂 datasets/
│   ├── 📂 processed/               # train.csv / val.csv / test.csv / dataset_stats.json
│   ├── 📂 raw/campus_corpus.txt    # Raw campus corpus
│   └── labels.json                 # Label definitions
│
├── 📂 models/
│   ├── 📂 bert-base-chinese/       # BERT pretrained model
│   ├── 📂 finetuned/               # Fine-tuned model
│   └── 📂 tokenizer/               # Tokenizer files
│
├── 📂 notebooks/download.ipynb     # Data download and processing
├── 📂 results/                     # training_results.json / evaluation_results.json
├── 📂 scripts/
│   ├── 📂 src/                     # setup_bert_model / fix_environment / fix_issues / fix_pytorch
│   ├── data_preprocess.py          # Data preprocessing
│   ├── train_bert.py               # BERT training
│   └── evaluate_cpu.py             # Evaluation in a CPU environment
│
├── main.py                         # Main program entry point
└── req.txt                         # Dependency list
```

## 📌 Notes

- This project is a **course final assignment**, archived now that the course has ended; **no further maintenance is provided**.
- The evaluation numbers are genuine artifacts under `results/` in the repository; to reproduce them, run `--evaluate` following the steps above.
- The corpus was collected in a campus setting and contains no personal sensitive information.

<sub>Course final assignment · autumn 2025 · code and results kept for reference</sub>
