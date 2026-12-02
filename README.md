<div align="center">

# 🏫 校园语料情感分析系统

**简体中文** · [English](README.en.md)

![Status](https://img.shields.io/badge/Status-Archived%20%7C%20%E5%B7%B2%E5%BD%92%E6%A1%A3%20%C2%B7%20%E5%AE%9E%E9%AA%8C%E7%8F%AD%E9%A1%B9%E7%9B%AE-6e7681?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-BERT-EE4C2C?style=flat-square) ![Flask](https://img.shields.io/badge/Flask-Web%20Demo-000000?style=flat-square) ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

**基于 BERT 的校园文本三分类情感分析系统 —— 2,128 行真实校园语料，测试集准确率 95.30%**

</div>

> [!WARNING]
> **维护状态：已归档 · 实验班项目（Archived · 25IFIEC）** — 深圳城市职业学院 25 级「智能·创造者创新实验班」课程/参赛留档项目，现已只读归档。核心主力项目请见 [Fish-under-sea 主页](https://github.com/Fish-under-sea)。

---

## 📚 项目简介

基于预训练语言模型（**BERT**）的校园文本情感分类系统，对校园场景下的中英文语料做**三分类**情感判断：**正面 / 负面 / 中性**。

项目覆盖一条完整的机器学习流水线：

```
数据准备  →  模型微调  →  评估  →  交互演示
   │            │          │         │
   ▼            ▼          ▼         ▼
语料清洗     BERT 微调   准确率/     命令行
标签映射     超参可调   混淆矩阵     + 网页
数据集划分              错误分析     双形态演示
```

## ✨ 主要特性

- **完整工作流** —— 数据准备 → 模型训练 → 评估 → 交互演示，一条命令跑通
- **优化数据处理** —— 智能数据分割、数据质量检查
- **详细评估报告** —— 准确率、分类报告、混淆矩阵、错误案例分析
- **双形态演示** —— 命令行交互 + Flask 网页版
- **配置灵活** —— 支持命令行参数与配置文件双通道覆盖
- **多种模型可选** —— `bert` / `qwen` / `simple` 三种模式

## 📊 实测结果（来自 `results/evaluation_results.json`）

> 以下数字均为仓库中已有的评估产物，可直接复现，非估计值。

| 指标 | 数值 |
|------|------|
| **准确率** | **95.30%** |
| 测试样本数 | 319 |
| 错误样本数 | 15（错误率 4.70%） |
| 宏平均 F1 | 0.9440 |
| 加权平均 F1 | 0.9527 |

**分类别表现**：

| 类别 | Precision | Recall | F1-score | 支撑样本 |
|:----:|:---------:|:------:|:--------:|:--------:|
| 正面 positive | 0.9625 | 0.9872 | **0.9747** | 156 |
| 负面 negative | 0.9500 | 0.9314 | 0.9406 | 102 |
| 中性 neutral | 0.9322 | 0.9016 | 0.9167 | 61 |

**混淆矩阵**（行 = 真实，列 = 预测）：

|  | 正面 | 负面 | 中性 |
|--|:----:|:----:|:----:|
| **正面** | 55 | 2 | 4 |
| **负面** | 1 | 154 | 1 |
| **中性** | 3 | 4 | 95 |

**⚠️ 典型错误样本**（项目保留了真实错例，便于分析模型短板）：

| 原文 | 真实 | 预测 | 置信度 | 分析 |
|------|:----:|:----:|:------:|------|
| 食堂的麻婆豆腐麻辣鲜香，拌饭吃绝了 | 正面 | 负面 | 0.93 | 「麻辣」被误判为负面信号 |
| 学生活动中心经常有各种展览 | 中性 | 负面 | 0.50 | 中性陈述缺显式情感词 |
| 校园里的树木都挂着标明树种的牌子 | 中性 | 正面 | 0.50 | 中性被误读为正面叙述 |
| 操场跑道外圈有碎石，容易带进跑道 | 负面 | 正面 | 0.74 | 描述性语句情感极性弱 |
| 校园里的流浪狗有时会追人，有点吓人 | 负面 | 中性 | 0.77 | 负面程度词未被有效捕捉 |

> 可以看出：**中性类最难**（F1 最低、混淆集中在正/负两侧），符合直觉 —— 客观陈述句缺少显式情感词，三分类边界天然模糊。

## 🗂️ 数据集

| 项 | 数值 |
|----|------|
| 原始语料 | `datasets/raw/campus_corpus.txt`，**107,441 字节 / 2,128 行** |
| 有效样本 | 2,122 |
| 划分方式 | 随机划分（random），比例 **7 : 1.5 : 1.5** |
| 训练集 | 1,485（正面 270 / 负面 742 / 中性 473） |
| 验证集 | 318（正面 59 / 负面 154 / 中性 105） |
| 测试集 | 319（正面 61 / 负面 156 / 中性 102） |
| 标签映射 | `positive=0` / `negative=1` / `neutral=2`（见 `datasets/labels.json`） |

> **注意数据不平衡**：负面样本（1,052）约为正面样本（390）的 2.7 倍，这是负面类 Recall 偏低（0.93）的原因之一。

## 🛠️ 技术栈

| 层 | 实现 |
|----|------|
| 语言 | Python（推荐 3.10，仓库内存在 `*.cpython-310.pyc`） |
| 深度学习 | PyTorch + Transformers（`bert-base-chinese`） |
| 数据处理 | pandas · numpy |
| NLP 模型 | `models/bert-base-chinese/`（预训练） → `models/finetuned/`（微调后） |
| Web 演示 | Flask（`app/app.py` + `app/templates/index.html`） |
| 环境管理 | conda |
| 模型分发 | Git LFS（`git lfs pull`） |

## 🚀 运行说明

### 环境配置

```bash
# 创建并激活环境
conda create -n movies
conda activate movies

# 安装依赖（使用清华源加速）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r req.txt

# 拉取实际模型文件（仓库使用 Git LFS 存储模型）
git lfs pull
```

### 代码运行

```bash
cd 'D:\你的文件目录\校园语料情感分析{期末大作业}\'

python .\main.py --all      # 运行完整训练流程
python .\main.py --demo     # 命令行交互式演示
python .\app\app.py         # 网页版演示
```

### 全部可用参数（实测自 `main.py` argparse）

| 参数 | 作用 |
|------|------|
| `--prepare-data` | 数据准备与清洗 |
| `--train` | 训练（通用入口） |
| `--train-bert` | 显式训练 BERT 模型 |
| `--train-simple` | 训练轻量级模型 |
| `--evaluate` | 模型评估，产出报告 |
| `--demo` | 命令行交互演示 |
| `--all` | 完整流水线（准备→训练→评估） |
| `--list-config` | 打印当前配置 |
| `--fix-env` | 环境修复 |
| `--setup-model` | 下载/配置 BERT 模型 |
| `--pretrained-model <路径>` | 覆盖预训练模型路径 |
| `--finetuned-model <路径>` | 覆盖微调模型路径 |
| `--device {cpu,cuda}` | 指定计算设备 |
| `--batch-size <N>` | 批大小 |
| `--num-epochs <N>` | 训练轮数 |
| `--max-length <N>` | 最大序列长度 |
| `--model-type {bert,qwen,simple}` | 选择模型类型 |

## 📁 项目结构

```text
校园情感分析系统/
│
├── 📂 app/                         # Web 应用
│   ├── 📂 static/                  # 静态资源（CSS, JS, 图片）
│   ├── 📂 templates/index.html     # 主页面
│   ├── 📂 configs/model_config.py  # 模型配置
│   └── app.py                      # Flask 应用主文件
│
├── 📂 cache/                       # huggingface / transformers 缓存
├── 📂 datasets/
│   ├── 📂 processed/               # train.csv / val.csv / test.csv / dataset_stats.json
│   ├── 📂 raw/campus_corpus.txt    # 原始校园语料库
│   └── labels.json                 # 标签定义
│
├── 📂 models/
│   ├── 📂 bert-base-chinese/       # BERT 预训练模型
│   ├── 📂 finetuned/               # 微调后的模型
│   └── 📂 tokenizer/               # Tokenizer 文件
│
├── 📂 notebooks/download.ipynb     # 数据下载与处理
├── 📂 results/                     # training_results.json / evaluation_results.json
├── 📂 scripts/
│   ├── 📂 src/                     # setup_bert_model / fix_environment / fix_issues / fix_pytorch
│   ├── data_preprocess.py          # 数据预处理
│   ├── train_bert.py               # BERT 训练
│   └── evaluate_cpu.py             # CPU 环境下评估
│
├── main.py                         # 主程序入口
└── req.txt                         # 依赖列表
```

## 📌 说明

- 本项目为**课程期末作业**，已结课归档，**不提供后续维护**。
- 评估数字为仓库内 `results/` 下真实产物，如需复现请按上述步骤运行 `--evaluate`。
- 语料为课程场景采集，不含个人敏感信息。

<sub>课程期末作业 · 2025 年秋季学期 · 代码与结果保留作参考</sub>