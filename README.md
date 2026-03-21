# 🇯🇴 Jordanian Dialect → Classical Arabic Translator

A fine-tuned NLP model that translates Jordanian Arabic dialect (عامية أردنية) into Classical Arabic (فصحى), built on top of Facebook's NLLB-600M multilingual model.

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| **BLEU Score (Validation)** | 41.6 |
| **Model** | facebook/nllb-200-distilled-600M |
| **Training Samples** | ~30,000 |
| **Training Epochs** | 2 |

## 🗂️ Project Structure

```
jordanian-dialect-translator/
├── app.py                        # Streamlit web application
├── jordanian_arabic_v2.py        # Training script
├── requirements.txt              # Python dependencies
└── README.md
```

> ⚠️ The trained model (`jordanian_to_fusha_model/`) is not included due to size. Download it separately or retrain using the training script.

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add the model
Place the trained model folder in the project root:
```
jordanian-dialect-translator/
└── jordanian_to_fusha_model/
    ├── config.json
    ├── pytorch_model.bin
    └── tokenizer files...
```

### 3. Run the web app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

## 🏋️ Train from Scratch

### Requirements
- Google Colab with T4 GPU (recommended)
- Dataset with columns: `Text`, `Text Corrected`, `Has Error`

### Steps
1. Upload your dataset to Google Drive
2. Update file paths in `jordanian_arabic_v2.py`
3. Run the training script in Google Colab

```python
# Install dependencies in Colab
!pip install transformers==4.44.0 tokenizers==0.19.1 datasets sacrebleu sentencepiece accelerate openpyxl -q
```

## 📦 Dataset

The dataset contains Jordanian dialect comments with the following columns:

| Column | Description |
|--------|-------------|
| `Text` | Original comment in Jordanian dialect |
| `Text Corrected` | Corrected Classical Arabic version |
| `Has Error` | 0 = clean row, 1 = skip |

Only rows with `Has Error == 0` are used for training.

**Available on Kaggle:** [Jordanian Dialect Dataset](https://www.kaggle.com/datasets/farresss/jordanian-dialect)

## 🌐 Web Application

The Streamlit app provides:
- Text input for Jordanian dialect
- One-click translation to Classical Arabic
- Adjustable beam search quality slider
- Ready-to-use example sentences

## ⚙️ Model Details

| Parameter | Value |
|-----------|-------|
| Base Model | `facebook/nllb-200-distilled-600M` |
| Source Language | `apc_Arab` (Levantine Arabic) |
| Target Language | `arb_Arab` (Modern Standard Arabic) |
| Max Input Length | 96 tokens |
| Max Output Length | 96 tokens |
| Batch Size | 32 (effective) |
| Learning Rate | 5e-4 |

## 🛠️ Tech Stack

- **PyTorch** — deep learning framework
- **HuggingFace Transformers** — model and training
- **Streamlit** — web interface
- **Google Colab** — training environment (T4 GPU)

## 📝 License

MIT License
