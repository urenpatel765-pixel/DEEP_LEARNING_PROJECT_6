# 🧠 Deep Learning Practical 6 — Transformer Architecture & NLP

**Exploring Attention Mechanisms, Transformer Architecture, Sentiment Analysis, and Text Generation**

---

## 📌 Project Overview

This project explores the fundamental concepts and practical implementation of the **Transformer architecture**, one of the most influential deep learning architectures in Natural Language Processing (NLP).

The practical demonstrates how attention mechanisms enable models to understand contextual relationships between words and how Transformer-based pretrained models can perform sentiment classification, text summarization, and text generation.

It also evaluates model performance under different input sequence lengths, measures inference time, and examines the reliability of generated factual responses.

---

## 👨‍🎓 Student Information

| **Field** | **Details** |
|---|---|
| **Student Name** | Patel Uren Bhupendrabhai |
| **Program** | MCA |
| **Semester** | Semester 1 |
| **Roll Number** | 11396 |
| **Project** | Deep Learning Practical 6 |
| **Topic** | Transformer Architecture & NLP |

---

## 🎯 Project Objectives

- Understand the fundamental concepts of Transformer architecture.
- Implement Scaled Dot-Product Attention.
- Explore Multi-Head Attention and Positional Encoding.
- Understand Transformer Encoder and Decoder structures.
- Implement Masked Self-Attention and Cross-Attention.
- Evaluate a pretrained sentiment classification model.
- Analyze model performance using different sequence lengths.
- Measure inference time and computational cost.
- Examine factual accuracy and hallucination in generated text.
- Develop a mini NLP text toolkit combining multiple text-processing tasks.

---

## 📚 Practical Tasks

### 🔹 Task 1: Transformer Fundamentals

Study the fundamental concepts of Transformer architecture and understand how attention mechanisms process sequential data.

### 🔹 Task 2: Scaled Dot-Product Attention

Explore the mathematical foundation of attention and understand how Query, Key, and Value vectors are used to calculate attention scores.

### 🔹 Task 3: Multi-Head Attention & Positional Encoding

Understand how multiple attention heads capture different relationships within text and how positional encoding provides word-order information.

### 🔹 Task 4: Transformer Encoder & Masked Self-Attention

Study the encoder architecture and explore how masked attention prevents models from accessing future tokens during autoregressive processing.

### 🔹 Task 5: Transformer Decoder & Cross-Attention

Understand the decoder structure and how cross-attention connects decoder representations with encoder outputs.

### 🔹 Task 6: Mini NLP Application & Model Evaluation

Develop and evaluate a practical NLP application using pretrained Transformer models.

This task includes:

- Sentiment classification on 200 IMDB movie reviews
- Accuracy, Precision, Recall, and F1-score evaluation
- Confusion matrix analysis
- Sequence truncation comparison at 64, 128, 256, and 512 tokens
- Inference time benchmarking
- Review analysis based on truncation length
- GPT-2 text generation and factuality evaluation
- Text toolkit implementation with sentiment analysis, summarization, token counting, and truncation detection
- Handling empty and long text inputs

---

## 🛠️ Technologies & Libraries

| **Technology** | **Purpose** |
|---|---|
| 🐍 Python | Programming language |
| 🔥 PyTorch | Deep learning framework |
| 🤗 Hugging Face Transformers | Pretrained Transformer models |
| 🤗 Hugging Face Datasets | Dataset loading and management |
| 🔢 NumPy | Numerical computation |
| 🐼 Pandas | Data handling and analysis |
| 📊 Matplotlib | Data visualization |
| 🎨 Seaborn | Statistical visualization |
| 📈 Scikit-learn | Evaluation metrics |
| 📓 Jupyter Notebook | Interactive development environment |

---

## 🤖 Pretrained Models Used

| **Model** | **Application** |
|---|---|
| `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Sentiment Classification |
| `google-t5/t5-small` | Text Summarization |
| `openai-community/gpt2` | Text Generation |

---

## 📊 Model Evaluation Results

The sentiment classification model was evaluated using a balanced sample of 200 IMDB reviews.

### Baseline Performance

| **Metric** | **Score** |
|---|---:|
| Accuracy | 88.00% |
| Precision | 92.22% |
| Recall | 83.00% |
| F1-Score | 87.37% |

### Sequence Length Comparison

| **Max Sequence Length** | **Accuracy** | **Precision** | **Recall** | **F1-Score** | **Reviews Affected** |
|---|---:|---:|---:|---:|---:|
| 64 | 79.00% | 80.21% | 77.00% | 78.57% | 198 / 200 |
| 128 | 82.50% | 85.71% | 78.00% | 81.68% | 170 / 200 |
| 256 | 87.00% | 89.36% | 84.00% | 86.60% | 83 / 200 |
| 512 | 88.00% | 92.22% | 83.00% | 87.37% | 29 / 200 |

**Observation:** Increasing the sequence length generally improved classification performance because the model could process more of the review text. However, longer sequences also increased inference time.

---

## ⚡ Inference Cost Benchmark

The forward-pass benchmark was performed using a batch size of 4.

| **Sequence Length** | **Tokens per Batch** | **Benchmark Time** |
|---|---:|---:|
| 64 | 256 | 0.2673 sec |
| 128 | 512 | 0.4471 sec |
| 256 | 1024 | 0.8069 sec |
| 512 | 2048 | 1.6391 sec |

**Observation:** The computational cost increased as the sequence length increased. This demonstrates the importance of selecting an appropriate sequence length based on the balance between performance and efficiency.

---

## 🔍 Text Generation & Hallucination Analysis

The GPT-2 model was tested using factual prompts to examine the reliability of generated text.

The evaluation focused on:

- Factual correctness
- Relevance to the input prompt
- Consistency of generated information
- Unsupported claims and hallucinations

The experiment demonstrated that pretrained language models can generate fluent text while still producing incorrect or misleading factual information.

---

## 🚀 Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

> Replace `YOUR-USERNAME` and `YOUR-REPOSITORY` with your GitHub username and repository name.

### 2️⃣ Create a Virtual Environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3️⃣ Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4️⃣ Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5️⃣ Run the Project

Open:

```text
DEEP_LEARNING_PROJECT_6.ipynb
```

Run the notebook cells sequentially from beginning to end.

---

## 📁 Project Structure

```text
Deep-Learning-Project-6/
│
├── DEEP_LEARNING_PROJECT_6.ipynb
│   └── Main practical notebook containing Tasks 1–6,
│       implementations, experiments, and evaluation results
│
├── DEEP_LEARNING_PROJECT_6_Professional_Report.pdf
│   └── Detailed academic project report
│
├── requirements.txt
│   └── Python package dependencies
│
├── README.md
│   └── Project overview, setup instructions, and results
│
└── .gitignore
    └── Files and folders excluded from version control
```

---

## 💻 System Requirements

- Python 3.10–3.12 recommended for broad package compatibility
- Jupyter Notebook or JupyterLab
- Internet connection for initial dataset and model downloads
- Sufficient RAM and disk space for pretrained models and datasets
- CPU support; compatible GPU or accelerator may improve performance

---

## ⚠️ Important Notes

- Pretrained models and datasets may be downloaded automatically during execution.
- The first run may take longer due to model and dataset downloads.
- CPU inference may be slower than GPU inference.
- Generated text may contain factual errors or hallucinations.
- Results may vary depending on package versions, hardware, and model execution settings.
- Review the notebook's outputs and rerun all cells to verify reproducibility before submission.

---

## 🧠 Learning Outcomes

Through this practical, the following concepts were explored:

- Transformer architecture and attention mechanisms
- Query, Key, and Value representations
- Multi-Head Attention
- Positional Encoding
- Encoder and Decoder architectures
- Masked Self-Attention and Cross-Attention
- Pretrained NLP model usage
- Sentiment classification and evaluation metrics
- Sequence truncation and performance trade-offs
- Inference benchmarking
- Text generation and hallucination analysis
- Integration of multiple NLP capabilities into a text toolkit

---

## 🏁 Conclusion

This practical provided hands-on experience with Transformer architecture and modern NLP workflows. It demonstrated how attention mechanisms process contextual information, how pretrained models can be applied to text classification and generation, and how input sequence length affects model performance and computational cost.

The evaluation also highlighted an important limitation of language generation systems: **fluent output does not always guarantee factual correctness**.

Overall, the project strengthened the understanding of deep learning concepts, practical NLP implementation, model evaluation, and responsible interpretation of AI-generated content.

---

## 📄 Project Documentation

- 📓 **Jupyter Notebook:** `DEEP_LEARNING_PROJECT_6.ipynb`
- 📘 **Detailed Report:** `DEEP_LEARNING_PROJECT_6_Professional_Report.pdf`
- 📦 **Dependencies:** `requirements.txt`

---

**✨ Deep Learning Practical 6 | Transformer Architecture & NLP ✨**

Developed by **Patel Uren Bhupendrabhai**
