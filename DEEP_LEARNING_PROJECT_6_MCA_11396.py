#!/usr/bin/env python
# coding: utf-8

# In[25]:


# ================================================================
# DEEP LEARNING PRACTICAL 6
# OPENING THE TRANSFORMER
# ================================================================
# Project: Attention, Encoder, Decoder & Inference
# Framework: PyTorch + Hugging Face Transformers
# Purpose: Transformer Inspection, Implementation & Evaluation
# ================================================================

display(HTML("""
<div style="
    background: linear-gradient(135deg, #172554, #1e40af);
    color: white;
    padding: 30px;
    border-radius: 14px;
    text-align: center;
    font-family: Arial, sans-serif;
">
    <h1 style="margin-bottom: 10px;">
        DEEP LEARNING PRACTICAL 6
    </h1>
    <h2 style="font-weight: normal; color: #bfdbfe;">
        Opening the Transformer
    </h2>
    <p style="font-size: 17px;">
        Attention • Encoder • Decoder • Inference with Pretrained Models
    </p>
    <hr style="border: 1px solid #93c5fd; margin: 20px 0;">
    <p><b>Student Name:</b> Patel Uren Bhupendrabhai</p>
    <p><b>Roll Number:</b> 11396</p>
    <p><b>Program:</b> MCA</p>
    <p><b>Practical:</b> 6</p>
</div>
"""))

# ------------------------------------------------
# 1. CORE PYTHON LIBRARIES
# ------------------------------------------------

import os
import sys
import time
import math
import random
import warnings
import platform
import json
import tarfile
import urllib.request
import shutil
import gc

from pathlib import Path
from collections import Counter


# ------------------------------------------------
# 2. NUMERICAL COMPUTATION & DATA PROCESSING
# ------------------------------------------------

import numpy as np
import pandas as pd


# ------------------------------------------------
# 3. DATA VISUALIZATION
# ------------------------------------------------

import matplotlib.pyplot as plt
import seaborn as sns


# ------------------------------------------------
# 4. DEEP LEARNING FRAMEWORK — PYTORCH
# ------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------
# 5. HUGGING FACE — TRANSFORMER ARCHITECTURES
# ------------------------------------------------

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForMaskedLM,
    AutoModelForTokenClassification,
    AutoModelForQuestionAnswering,
    set_seed
)


# ------------------------------------------------
# 6. DATASET MANAGEMENT
# ------------------------------------------------

from datasets import (
    load_dataset,
    Dataset,
    DatasetDict
)


# ------------------------------------------------
# 7. MODEL EVALUATION & PERFORMANCE METRICS
# ------------------------------------------------

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve
)


# ------------------------------------------------
# 8. PROGRESS MONITORING
# ------------------------------------------------

from tqdm.auto import tqdm


# ------------------------------------------------
# 9. JUPYTER NOTEBOOK — HTML, MARKDOWN & DISPLAY
# ------------------------------------------------

from IPython.display import (
    display,
    HTML,
    Markdown
)


# ------------------------------------------------
# 10. REPRODUCIBILITY & RANDOM SEED
# ------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
set_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ------------------------------------------------
# 11. DEVICE CONFIGURATION
# ------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------------------------
# 12. VISUALIZATION CONFIGURATION
# ------------------------------------------------

sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["font.size"] = 11


# ------------------------------------------------
# 13. WARNING CONFIGURATION
# ------------------------------------------------

warnings.filterwarnings(
    "ignore",
    category=FutureWarning
)


# ------------------------------------------------
# 14. IMPORT & ENVIRONMENT VERIFICATION
# ------------------------------------------------

print("=" * 70)
print(" DEEP LEARNING PRACTICAL 6 | IMPORT VERIFICATION")
print("=" * 70)

print("\n[OK] Core Python Libraries")
print("[OK] File & Dataset Management")
print("[OK] NumPy & Pandas")
print("[OK] Matplotlib & Seaborn")
print("[OK] PyTorch")
print("[OK] Hugging Face Transformers")
print("[OK] Hugging Face Datasets")
print("[OK] Scikit-learn Evaluation Metrics")
print("[OK] TQDM Progress Monitoring")
print("[OK] Jupyter HTML & Markdown Display")
print("[OK] Reproducibility Configuration")
print("[OK] Device Configuration")

print("\n" + "-" * 70)
print("ENVIRONMENT INFORMATION")
print("-" * 70)

print("Python Version       :", platform.python_version())
print("PyTorch Version      :", torch.__version__)
print("NumPy Version        :", np.__version__)
print("Pandas Version       :", pd.__version__)
print("Transformers Version :", __import__("transformers").__version__)
print("Datasets Version     :", __import__("datasets").__version__)
print("Scikit-learn Version :", __import__("sklearn").__version__)
print("Execution Device     :", DEVICE)
print("Random Seed          :", SEED)

print("\n" + "=" * 70)
print(" ALL LIBRARIES & ENVIRONMENT CONFIGURED SUCCESSFULLY")
print("=" * 70)


# In[7]:


# =====================================================================
# DEEP LEARNING PRACTICAL 6
# TASK 1: TRANSFORMER FUNDAMENTALS
# History | NLP Pipeline | Tokenization | Batching | Configuration
# =====================================================================

# ---------------------------------------------------------------------
# SECTION 1: WARNING CONFIGURATION
# ---------------------------------------------------------------------

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

warnings.filterwarnings(
    "ignore",
    message="You are sending unauthenticated requests to the HF Hub"
)

warnings.filterwarnings(
    "ignore",
    message=".*symlinks.*",
    category=UserWarning
)

# ---------------------------------------------------------------------
# SECTION 2: PROFESSIONAL HTML TASK INTRODUCTION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#172554,#1d4ed8,#2563eb);
    color:white;
    padding:30px;
    border-radius:15px;
    font-family:Arial,sans-serif;
    margin-bottom:20px;
">
    <h1 style="text-align:center;">
        TASK 1: TRANSFORMER FUNDAMENTALS
    </h1>

    <h3 style="text-align:center;color:#bfdbfe;">
        History • NLP Pipeline • Tokenization • Batching • Configuration
    </h3>

    <hr style="border:1px solid #93c5fd;">

    <h3>Objective</h3>
    <p>
        Study the evolution of Transformer architectures and understand
        how pretrained NLP models convert text into numerical
        representations for machine learning.
    </p>

    <h3>Practical Activities</h3>
    <ul>
        <li>Explore the history of Transformer models.</li>
        <li>Understand the NLP processing pipeline.</li>
        <li>Perform tokenization using a pretrained tokenizer.</li>
        <li>Inspect token IDs, attention masks and padding.</li>
        <li>Perform batch tokenization of multiple sentences.</li>
        <li>Inspect pretrained model configuration parameters.</li>
    </ul>

    <hr style="border:1px solid #93c5fd;">

    <p style="text-align:center;">
        <b>Deep Learning Practical 6 | MCA</b>
    </p>
</div>
"""))

# ---------------------------------------------------------------------
# SECTION 3: 1.1 HISTORICAL DEVELOPMENT OF TRANSFORMER MODELS
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
1.1 Historical Development of Transformer Models
</h2>

<p>
Transformers revolutionized Natural Language Processing by using
attention mechanisms to learn contextual relationships between words.
The following table highlights important developments.
</p>
"""))

transformer_history = [
    [2017, "Transformer",
     "Introduced the self-attention-based architecture."],

    [2018, "BERT",
     "Introduced bidirectional contextual language representations."],

    [2018, "GPT",
     "Applied decoder-based Transformers to generative language modeling."],

    [2019, "GPT-2",
     "Demonstrated large-scale language generation."],

    [2019, "DistilBERT",
     "Used knowledge distillation to create a smaller BERT model."],

    [2020, "T5",
     "Unified NLP tasks using a text-to-text framework."]
]

history_df = pd.DataFrame(
    transformer_history,
    columns=["Year", "Model", "Major Contribution"]
)

display(
    history_df.style
    .hide(axis="index")
    .set_properties(**{
        "text-align": "left",
        "padding": "10px"
    })
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", "#1d4ed8"),
                ("color", "white"),
                ("font-weight", "bold"),
                ("text-align", "left")
            ]
        }
    ])
)

# ---------------------------------------------------------------------
# SECTION 4: 1.2 STANDARD NLP PROCESSING PIPELINE
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
1.2 Standard NLP Processing Pipeline
</h2>
"""))

pipeline_stages = [
    "Raw Text Input",
    "Text Preprocessing",
    "Tokenization",
    "Token IDs and Attention Mask Generation",
    "Embedding and Positional Information",
    "Transformer Model Processing",
    "Contextual Representation / Prediction",
    "Output Decoding and Interpretation"
]

pipeline_df = pd.DataFrame({
    "Stage": range(1, 9),
    "Processing Step": pipeline_stages
})

display(
    pipeline_df.style
    .hide(axis="index")
    .set_properties(**{
        "padding": "8px"
    })
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", "#1d4ed8"),
                ("color", "white"),
                ("font-weight", "bold")
            ]
        }
    ])
)

display(HTML("""
<div style="
    background:#eff6ff;
    border-left:5px solid #2563eb;
    padding:15px;
    border-radius:8px;
    font-family:Arial,sans-serif;
">
    <b>Pipeline Explanation</b>
    <p>
        Text is converted into tokens and numerical IDs.
        The Transformer model processes these representations using
        attention mechanisms to generate contextual representations
        or predictions. The final output is interpreted or decoded
        according to the NLP task.
    </p>
</div>
"""))

# ---------------------------------------------------------------------
# SECTION 5: 1.3 PRETRAINED TOKENIZER DEMONSTRATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
1.3 Pretrained Tokenizer Demonstration
</h2>

<p>
A tokenizer converts text into tokens and maps each token to a
numerical ID that can be processed by a Transformer model.
</p>
"""))

MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

sample_text = (
    "Transformers use attention mechanisms to understand "
    "relationships between words in natural language."
)

tokens = tokenizer.tokenize(sample_text)

token_ids = tokenizer.encode(
    sample_text,
    add_special_tokens=True
)

print("=" * 70)
print("PRETRAINED TOKENIZER ANALYSIS")
print("=" * 70)

print("\nOriginal Text:")
print(sample_text)

print("\nTokenized Output:")
print(tokens)

tokenizer_df = pd.DataFrame({
    "Token": tokenizer.convert_ids_to_tokens(token_ids),
    "Token ID": token_ids
})

print("\nTokens and Numerical IDs:")
display(tokenizer_df.style.hide(axis="index"))

print("\nDecoded Text:")
print(tokenizer.decode(token_ids))

# ---------------------------------------------------------------------
# SECTION 6: 1.4 TOKEN IDs, ATTENTION MASKS, PADDING AND TRUNCATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
1.4 Token IDs, Attention Masks, Padding and Truncation
</h2>

<p>
Attention masks identify real tokens and padding tokens.
Usually, 1 indicates a valid token and 0 indicates padding.
Truncation restricts the sequence length to a maximum value.
</p>
"""))

sentences = [
    "Transformers process language using attention.",
    "BERT learns contextual representations.",
    "Deep learning models require numerical input."
]

encoded_batch = tokenizer(
    sentences,
    padding=True,
    truncation=True,
    max_length=20,
    return_tensors="pt"
)

print("Batch Input Sentences:")

for index, sentence in enumerate(sentences, start=1):
    print(f"{index}. {sentence}")

print("\nBatch Input IDs:")
print(encoded_batch["input_ids"])

print("\nBatch Attention Masks:")
print(encoded_batch["attention_mask"])

print("\nBatch Tensor Shape:")
print(encoded_batch["input_ids"].shape)

batch_tokens = [
    tokenizer.convert_ids_to_tokens(row.tolist())
    for row in encoded_batch["input_ids"]
]

batch_df = pd.DataFrame({
    "Sentence": sentences,
    "Tokens": batch_tokens,
    "Input IDs": encoded_batch["input_ids"].tolist(),
    "Attention Mask": encoded_batch["attention_mask"].tolist()
})

print("\nBatch Tokenization Results:")
display(batch_df.style.hide(axis="index"))

display(HTML("""
<div style="
    background:#f0fdf4;
    border-left:5px solid #16a34a;
    padding:15px;
    border-radius:8px;
    font-family:Arial,sans-serif;
">
    <b>Observation</b>
    <p>
        All sentences in a batch are converted into numerical
        representations. Padding is added to shorter sequences
        to make their lengths equal. The attention mask identifies
        which positions contain actual tokens and which contain padding.
    </p>
</div>
"""))

# ---------------------------------------------------------------------
# SECTION 7: 1.5 PRETRAINED TRANSFORMER MODEL CONFIGURATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
1.5 Pretrained Transformer Model Configuration
</h2>

<p>
Model configuration contains important architectural parameters,
including hidden size, number of Transformer layers, attention heads,
vocabulary size and maximum sequence length.
</p>
"""))

model_config = AutoConfig.from_pretrained(MODEL_NAME)

config_details = {
    "Model Name": MODEL_NAME,
    "Model Type": model_config.model_type,
    "Hidden Size": getattr(model_config, "dim", None),
    "Number of Transformer Layers": getattr(model_config, "n_layers", None),
    "Number of Attention Heads": getattr(model_config, "n_heads", None),
    "Vocabulary Size": getattr(model_config, "vocab_size", None),
    "Maximum Position Embeddings": getattr(
        model_config, "max_position_embeddings", None
    ),
    "Number of Labels": getattr(model_config, "num_labels", None)
}

config_df = pd.DataFrame(
    list(config_details.items()),
    columns=["Configuration Parameter", "Value"]
)

display(config_df.style.hide(axis="index"))

# ---------------------------------------------------------------------
# SECTION 8: TASK 1 CONCLUSION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#064e3b,#047857);
    color:white;
    padding:25px;
    border-radius:12px;
    font-family:Arial,sans-serif;
    margin-top:20px;
">
    <h2 style="text-align:center;">
        TASK 1 COMPLETED SUCCESSFULLY
    </h2>

    <hr style="border:1px solid #6ee7b7;">

    <h3>Conclusion</h3>

    <p>
        The evolution of Transformer architectures and the standard NLP
        processing pipeline were studied. A pretrained DistilBERT
        tokenizer was used to convert text into tokens and numerical IDs.
        Batch tokenization, padding, attention masks and model
        configuration parameters were examined.
    </p>

    <h3>Learning Outcomes</h3>

    <ul>
        <li>Understood the development of Transformer models.</li>
        <li>Explored the standard NLP processing pipeline.</li>
        <li>Performed tokenization using a pretrained tokenizer.</li>
        <li>Inspected token IDs and decoded text.</li>
        <li>Examined batching, padding and attention masks.</li>
        <li>Inspected pretrained model architecture parameters.</li>
    </ul>

    <p style="text-align:center;color:#d1fae5;">
        Deep Learning Practical 6 | Task 1
    </p>
</div>
"""))

print("\n" + "=" * 70)
print("TASK 1: TRANSFORMER FUNDAMENTALS")
print("ALL SECTIONS EXECUTED SUCCESSFULLY")
print("=" * 70)


# In[13]:


# =====================================================================
# DEEP LEARNING PRACTICAL 6
# TASK 2: SCALED DOT-PRODUCT ATTENTION
# Query | Key | Value | Softmax | Scaling | Luong Attention
# Self-Attention | Permutation Equivariance | DistilBERT Visualization
# =====================================================================

# ---------------------------------------------------------------------
# SECTION 1: WARNING CONFIGURATION
# ---------------------------------------------------------------------

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

warnings.filterwarnings(
    "ignore",
    message="You are sending unauthenticated requests to the HF Hub"
)

warnings.filterwarnings(
    "ignore",
    message=".*symlinks.*",
    category=UserWarning
)

# Suppress expected Hugging Face checkpoint loading reports.
# Genuine Python exceptions will still be displayed.

hf_logging.set_verbosity_error()

# ---------------------------------------------------------------------
# SECTION 2: PROFESSIONAL HTML TASK INTRODUCTION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#172554,#1d4ed8,#2563eb);
    color:white;
    padding:30px;
    border-radius:15px;
    font-family:Arial,sans-serif;
    margin-bottom:20px;
">
    <h1 style="text-align:center;">
        TASK 2: SCALED DOT-PRODUCT ATTENTION
    </h1>

    <h3 style="text-align:center;color:#bfdbfe;">
        Query • Key • Value • Softmax • Scaling • Self-Attention
    </h3>

    <hr style="border:1px solid #93c5fd;">

    <h3>Objective</h3>

    <p>
        Understand the mathematical operation of scaled dot-product
        attention and explore how Transformer models calculate
        attention weights to learn contextual relationships between tokens.
    </p>

    <h3>Practical Activities</h3>

    <ul>
        <li>Understand Query, Key and Value representations.</li>
        <li>Implement scaled dot-product attention.</li>
        <li>Analyze Softmax normalization and scaling.</li>
        <li>Compare Luong Attention and Self-Attention.</li>
        <li>Demonstrate permutation equivariance.</li>
        <li>Extract attention weights from pretrained DistilBERT.</li>
        <li>Visualize attention weights using a heatmap.</li>
    </ul>

    <hr style="border:1px solid #93c5fd;">

    <p style="text-align:center;">
        <b>Deep Learning Practical 6 | MCA</b>
    </p>
</div>
"""))

# ---------------------------------------------------------------------
# SECTION 3: 2.1 QUERY, KEY AND VALUE REPRESENTATIONS
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
2.1 Query, Key and Value Representations
</h2>

<p>
Query represents what a token is searching for, Key represents
what information a token contains, and Value represents the
information that can be aggregated using attention weights.
</p>
"""))

Q = torch.tensor([
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0]
])

K = torch.tensor([
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 0.0]
])

V = torch.tensor([
    [10.0, 0.0],
    [0.0, 10.0],
    [5.0, 5.0]
])

print("=" * 70)
print("QUERY, KEY AND VALUE REPRESENTATIONS")
print("=" * 70)

print("\nQuery Matrix (Q):")
print(Q)

print("\nKey Matrix (K):")
print(K)

print("\nValue Matrix (V):")
print(V)

print("\nMatrix Shapes:")
print("Q:", tuple(Q.shape))
print("K:", tuple(K.shape))
print("V:", tuple(V.shape))

# ---------------------------------------------------------------------
# SECTION 4: 2.2 SCALED DOT-PRODUCT ATTENTION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
2.2 Scaled Dot-Product Attention
</h2>

<p>
Scaled Dot-Product Attention calculates similarity between Query
and Key vectors, divides the scores by the square root of the key
dimension, applies Softmax, and uses the resulting weights to
combine Value vectors.
</p>

<div style="background:#eff6ff;padding:15px;border-radius:8px;">
<b>Formula:</b><br>
Attention(Q, K, V) = softmax(QKᵀ / √dₖ)V
</div>
"""))

d_k = Q.shape[-1]

raw_scores = torch.matmul(Q, K.T)

scaled_scores = raw_scores / math.sqrt(d_k)

attention_weights = F.softmax(scaled_scores, dim=-1)

attention_output = torch.matmul(attention_weights, V)

print("=" * 70)
print("SCALED DOT-PRODUCT ATTENTION")
print("=" * 70)

print("\nRaw Attention Scores (QKᵀ):")
print(raw_scores)

print("\nScaled Attention Scores (QKᵀ / √dₖ):")
print(scaled_scores)

print("\nSoftmax Attention Weights:")
print(attention_weights)

print("\nFinal Attention Output:")
print(attention_output)

print("\nAttention Weight Row Sums:")
print(attention_weights.sum(dim=-1))

assert torch.allclose(
    attention_weights.sum(dim=-1),
    torch.ones(Q.shape[0]),
    atol=1e-6
)

print("\nValidation: Attention weights sum to 1.")

# ---------------------------------------------------------------------
# SECTION 5: 2.3 SOFTMAX NORMALIZATION AND SCALING
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
2.3 Softmax Normalization and Scaling
</h2>

<p>
Scaling reduces the magnitude of dot-product scores before
Softmax normalization. This helps prevent the Softmax distribution
from becoming excessively concentrated when the key dimension is large.
</p>
"""))

sample_scores = torch.tensor([[10.0, 20.0, 30.0]])

softmax_without_scaling = F.softmax(sample_scores, dim=-1)

scaling_factor = math.sqrt(64)

softmax_with_scaling = F.softmax(
    sample_scores / scaling_factor,
    dim=-1
)

softmax_comparison = pd.DataFrame({
    "Score": sample_scores.flatten().tolist(),
    "Softmax Without Scaling":
        softmax_without_scaling.flatten().tolist(),
    "Softmax With Scaling (d_k=64)":
        softmax_with_scaling.flatten().tolist()
})

print("=" * 70)
print("SOFTMAX NORMALIZATION AND SCALING")
print("=" * 70)

print("\nOriginal Scores:")
print(sample_scores)

print("\nScaling Factor √64 =", scaling_factor)

print("\nSoftmax Comparison:")
display(softmax_comparison.style.hide(axis="index"))

plt.figure(figsize=(9, 5))

x = np.arange(3)
width = 0.35

plt.bar(
    x - width / 2,
    softmax_without_scaling.numpy().flatten(),
    width,
    label="Without Scaling"
)

plt.bar(
    x + width / 2,
    softmax_with_scaling.numpy().flatten(),
    width,
    label="With Scaling"
)

plt.xticks(x, ["Score 10", "Score 20", "Score 30"])
plt.ylabel("Softmax Probability")
plt.title("Effect of Scaling on Softmax Distribution")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

print("""
Observation:
Without scaling, Softmax produces a highly concentrated distribution.
Scaling the scores reduces their magnitude and makes the distribution
less extreme. In Transformer attention, this helps maintain stable
gradient behavior during training.
""")

# ---------------------------------------------------------------------
# SECTION 6: 2.4 LUONG ATTENTION VS SELF-ATTENTION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
2.4 Luong Attention vs Self-Attention
</h2>

<p>
Luong Attention is commonly used in encoder-decoder architectures
to align decoder queries with encoder outputs. Self-Attention
calculates relationships between tokens within the same sequence.
</p>
"""))

comparison_df = pd.DataFrame({
    "Feature": [
        "Query Source",
        "Key Source",
        "Value Source",
        "Purpose",
        "Typical Application"
    ],
    "Luong Attention": [
        "Decoder hidden state",
        "Encoder hidden states",
        "Encoder hidden states",
        "Align decoder with encoder information",
        "Encoder-Decoder models"
    ],
    "Self-Attention": [
        "Input sequence representations",
        "Same input sequence",
        "Same input sequence",
        "Learn relationships within a sequence",
        "Transformer encoders and decoders"
    ]
})

display(comparison_df.style.hide(axis="index"))

# ---------------------------------------------------------------------
# SECTION 7: 2.5 PERMUTATION EQUIVARIANCE
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
2.5 Permutation Equivariance
</h2>

<p>
Self-Attention without positional encoding is permutation equivariant.
If the input token order is permuted, the output representations
are permuted in the same way.
</p>
"""))

X = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0]
])

def self_attention(input_tensor):

    key_dimension = input_tensor.shape[-1]

    scores = torch.matmul(
        input_tensor,
        input_tensor.T
    ) / math.sqrt(key_dimension)

    weights = F.softmax(scores, dim=-1)

    output = torch.matmul(weights, input_tensor)

    return output, weights

original_output, original_weights = self_attention(X)

permutation = torch.tensor([2, 0, 1])

X_permuted = X[permutation]

permuted_output, permuted_weights = self_attention(X_permuted)

expected_output = original_output[permutation]

print("=" * 70)
print("PERMUTATION EQUIVARIANCE")
print("=" * 70)

print("\nOriginal Input:")
print(X)

print("\nOriginal Self-Attention Output:")
print(original_output)

print("\nPermuted Input:")
print(X_permuted)

print("\nOutput From Permuted Input:")
print(permuted_output)

print("\nExpected Permuted Original Output:")
print(expected_output)

equivariance_result = torch.allclose(
    permuted_output,
    expected_output,
    atol=1e-6
)

print("\nPermutation Equivariance Verified:", equivariance_result)

assert equivariance_result, "Permutation equivariance test failed."

print("""
Observation:
The output changes its order in the same way as the input.
Self-Attention alone does not identify absolute token positions.
Positional encoding is used in Transformer models to provide
information about token order.
""")

# ---------------------------------------------------------------------
# SECTION 8: 2.6 DISTILBERT ATTENTION EXTRACTION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
2.6 DistilBERT Attention Extraction
</h2>

<p>
A pretrained DistilBERT model is used to extract attention tensors
from its Transformer layers. Each attention tensor contains attention
weights for every head and token position.
</p>
"""))

MODEL_NAME = "distilbert-base-uncased"

print("Loading pretrained DistilBERT tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModel.from_pretrained(
    MODEL_NAME,
    output_attentions=True,
    attn_implementation="eager"
)

model.eval()

sample_text = (
    "Transformers use attention to understand context in language."
)

inputs = tokenizer(
    sample_text,
    return_tensors="pt"
)

with torch.no_grad():
    outputs = model(**inputs)

attentions = outputs.attentions

tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0]
)

print("\nInput Text:")
print(sample_text)

print("\nTokenized Input:")
print(tokens)

print("\nNumber of Transformer Layers:")
print(len(attentions))

print("\nModel Configuration:")
print("Hidden Dimension:", model.config.dim)
print("Attention Heads:", model.config.n_heads)
print("Transformer Layers:", model.config.n_layers)

attention_shapes = []

for layer_index, layer_attention in enumerate(attentions):

    shape = tuple(layer_attention.shape)

    attention_shapes.append({
        "Layer": layer_index + 1,
        "Attention Tensor Shape": shape
    })

    print(
        f"Layer {layer_index + 1} Attention Shape:",
        shape
    )

attention_shape_df = pd.DataFrame(attention_shapes)

print("\nAttention Tensor Shape Summary:")
display(attention_shape_df.style.hide(axis="index"))

# ---------------------------------------------------------------------
# SECTION 9: 2.7 ATTENTION WEIGHT HEATMAP
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:2px solid #93c5fd;padding-bottom:8px;">
2.7 Attention Weight Heatmap
</h2>

<p>
The heatmap displays the attention weights of one selected
Transformer layer and attention head. Each row represents a query
token, while each column represents a key token.
</p>
"""))

layer_index = 0
head_index = 0

attention_matrix = attentions[layer_index][0, head_index].cpu().numpy()

print("\nSelected Layer:", layer_index + 1)
print("Selected Attention Head:", head_index + 1)
print("Attention Matrix Shape:", attention_matrix.shape)

print("\nAttention Matrix:")

display(pd.DataFrame(
    attention_matrix,
    index=tokens,
    columns=tokens
).round(4))

plt.figure(figsize=(12, 8))

sns.heatmap(
    attention_matrix,
    xticklabels=tokens,
    yticklabels=tokens,
    cmap="YlGnBu",
    annot=True,
    fmt=".2f",
    linewidths=0.4
)

plt.title(
    f"DistilBERT Attention Heatmap | Layer {layer_index + 1} | Head {head_index + 1}",
    fontsize=14
)

plt.xlabel("Key Tokens")
plt.ylabel("Query Tokens")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# SECTION 10: TASK 2 CONCLUSION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#064e3b,#047857);
    color:white;
    padding:25px;
    border-radius:12px;
    font-family:Arial,sans-serif;
    margin-top:20px;
">
    <h2 style="text-align:center;">
        TASK 2 COMPLETED SUCCESSFULLY
    </h2>

    <hr style="border:1px solid #6ee7b7;">

    <h3>Conclusion</h3>

    <p>
        Scaled Dot-Product Attention was implemented using Query,
        Key and Value matrices. The effect of scaling and Softmax
        normalization was analyzed. Luong Attention and Self-Attention
        were compared, and permutation equivariance was verified.
        Attention weights were extracted from a pretrained DistilBERT
        model and visualized using a heatmap.
    </p>

    <h3>Learning Outcomes</h3>

    <ul>
        <li>Understood Query, Key and Value representations.</li>
        <li>Implemented Scaled Dot-Product Attention mathematically.</li>
        <li>Analyzed Softmax normalization and scaling.</li>
        <li>Compared Luong Attention and Self-Attention.</li>
        <li>Verified permutation equivariance experimentally.</li>
        <li>Extracted attention tensors from DistilBERT.</li>
        <li>Visualized token-level attention weights using a heatmap.</li>
    </ul>

    <p style="text-align:center;color:#d1fae5;">
        Deep Learning Practical 6 | Task 2
    </p>
</div>
"""))

print("\n" + "=" * 70)
print("TASK 2: SCALED DOT-PRODUCT ATTENTION")
print("ALL SECTIONS EXECUTED SUCCESSFULLY")
print("=" * 70)


# In[15]:


# =====================================================================
# DEEP LEARNING PRACTICAL 6
# TASK 3: MULTI-HEAD ATTENTION & POSITIONAL ENCODING
# Attention Head Inspection | Entropy Analysis | Positional Encodings
# Layer Normalization | Batch Normalization
# =====================================================================

# ---------------------------------------------------------------------
# TASK 3: INTRODUCTION
# ---------------------------------------------------------------------

display(HTML("""
<div style="background:linear-gradient(135deg,#064e3b,#047857,#10b981);
color:white;padding:28px;border-radius:15px;font-family:Arial,sans-serif;
margin-bottom:20px;">
<h1 style="text-align:center;">TASK 3: MULTI-HEAD ATTENTION & POSITIONAL ENCODING</h1>
<h3 style="text-align:center;color:#a7f3d0;">
Attention Heads • Entropy • Position • LayerNorm • BatchNorm
</h3>
<hr style="border:1px solid #6ee7b7;">
<h3>Objective</h3>
<p>Explore multi-head attention using pretrained DistilBERT, inspect attention
heads and entropy, implement sinusoidal positional encoding, examine learned
position embeddings, and compare Layer Normalization with Batch Normalization.</p>
<h3>Practical Activities</h3>
<ul>
<li>Inspect the architecture and dimensions of multi-head attention.</li>
<li>Extract attention maps and calculate entropy for each head.</li>
<li>Visualize attention entropy across layers and heads.</li>
<li>Implement sinusoidal positional encoding and visualize it.</li>
<li>Study the effect of position on token representations.</li>
<li>Inspect learned positional embeddings from a pretrained Transformer.</li>
<li>Implement LayerNorm manually and compare with PyTorch LayerNorm and BatchNorm.</li>
</ul>
<p style="text-align:center;"><b>Deep Learning Practical 6 | Task 3</b></p>
</div>
"""))

# ---------------------------------------------------------------------
# 3.1 MULTI-HEAD ATTENTION ARCHITECTURE
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#047857;border-bottom:2px solid #6ee7b7;padding-bottom:8px;">
3.1 Multi-Head Attention Architecture</h2>
<p>Multi-Head Attention performs several attention operations in parallel.
Each head can learn to focus on different relationships among tokens.
The outputs of all heads are concatenated and projected to form the final
representation.</p>
<div style="background:#ecfdf5;padding:18px;border-radius:10px;text-align:center;
font-size:18px;color:#064e3b;">
MultiHead(Q,K,V) = Concat(head₁, head₂, …, headₕ) W<sup>O</sup><br><br>
headᵢ = Attention(QWᵢ<sup>Q</sup>, KWᵢ<sup>K</sup>, VWᵢ<sup>V</sup>)
</div>
<p>For DistilBERT base: hidden dimension = 768, attention heads = 12,
and head dimension = 768 / 12 = 64.</p>
"""))

MODEL_NAME = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

previous_hf_verbosity = hf_logging.get_verbosity()
hf_logging.set_verbosity_error()
try:
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        output_attentions=True,
        attn_implementation="eager"
    )
finally:
    hf_logging.set_verbosity(previous_hf_verbosity)

model.eval()

architecture_df = pd.DataFrame({
    "Property": ["Model", "Transformer Layers", "Hidden Dimension",
                 "Attention Heads", "Dimension per Head", "Vocabulary Size"],
    "Value": [model.__class__.__name__, model.config.n_layers,
              model.config.dim, model.config.n_heads,
              model.config.dim // model.config.n_heads,
              model.config.vocab_size]
})
display(architecture_df.style.hide(axis="index"))

assert model.config.dim % model.config.n_heads == 0
print("Architecture validation: hidden dimension divides evenly across heads.")

# ---------------------------------------------------------------------
# 3.2 EXTRACT REAL ATTENTION HEADS
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#047857;border-bottom:2px solid #6ee7b7;padding-bottom:8px;">
3.2 Extracting and Inspecting Attention Heads</h2>
<p>Attention weights are extracted from each Transformer layer. The tensor
format is (batch, heads, query tokens, key tokens). This allows us to inspect
how every head distributes attention across the input sequence.</p>
"""))

sample_text = "The transformer uses attention to connect words with context."
inputs = tokenizer(sample_text, return_tensors="pt")
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

with torch.no_grad():
    outputs = model(**inputs)

attentions = outputs.attentions
print("Input text:", sample_text)
print("Tokens:", tokens)
print("Number of attention layers:", len(attentions))
print("First layer attention shape:", tuple(attentions[0].shape))

shape_rows = []
for layer_idx, layer_attention in enumerate(attentions, start=1):
    shape_rows.append({
        "Layer": layer_idx,
        "Tensor Shape": str(tuple(layer_attention.shape)),
        "Heads": layer_attention.shape[1],
        "Sequence Length": layer_attention.shape[-1]
    })
display(pd.DataFrame(shape_rows).style.hide(axis="index"))

# Show one selected head's attention matrix
selected_layer = 0
selected_head = 0
selected_attention = attentions[selected_layer][0, selected_head].cpu().numpy()

display(HTML("""
<h3 style="color:#065f46;">Example: Layer 1, Head 1 Attention Matrix</h3>
<p>Each row represents a query token and each column represents a key token.
The values show how attention is distributed over the sequence.</p>
"""))

display(pd.DataFrame(selected_attention, index=tokens, columns=tokens).round(3))

plt.figure(figsize=(12, 8))
sns.heatmap(selected_attention, xticklabels=tokens, yticklabels=tokens,
            cmap="mako", annot=True, fmt=".2f", linewidths=0.25)
plt.title("DistilBERT Layer 1 - Head 1 Attention Map")
plt.xlabel("Key Tokens")
plt.ylabel("Query Tokens")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# 3.3 ATTENTION ENTROPY PER HEAD
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#047857;border-bottom:2px solid #6ee7b7;padding-bottom:8px;">
3.3 Attention Entropy and Head Inspection</h2>
<p>Attention entropy measures how spread out an attention distribution is.
Lower entropy indicates attention concentrated on fewer tokens, while higher
entropy indicates a more distributed attention pattern. Entropy is averaged
over query-token positions for each head.</p>
<div style="background:#ecfdf5;padding:15px;border-radius:8px;color:#064e3b;">
H(P) = − Σ pᵢ log(pᵢ)
</div>
"""))

entropy_rows = []
entropy_matrix = []

for layer_idx, layer_attention in enumerate(attentions, start=1):
    # Shape: batch, heads, query, key. Use batch item 0.
    layer_np = layer_attention[0].cpu().numpy()
    per_head_entropy = []
    for head_idx in range(layer_np.shape[0]):
        probabilities = np.clip(layer_np[head_idx], 1e-12, 1.0)
        row_entropy = -np.sum(probabilities * np.log(probabilities), axis=-1)
        mean_entropy = float(np.mean(row_entropy))
        per_head_entropy.append(mean_entropy)
        entropy_rows.append({
            "Layer": layer_idx,
            "Head": head_idx + 1,
            "Mean Attention Entropy": mean_entropy
        })
    entropy_matrix.append(per_head_entropy)

entropy_df = pd.DataFrame(entropy_rows)
display(entropy_df.style.format({"Mean Attention Entropy": "{:.4f}"}).hide(axis="index"))

entropy_matrix = np.array(entropy_matrix)

plt.figure(figsize=(12, 6))
sns.heatmap(entropy_matrix, annot=True, fmt=".2f", cmap="crest",
            xticklabels=[f"Head {i}" for i in range(1, model.config.n_heads + 1)],
            yticklabels=[f"Layer {i}" for i in range(1, model.config.n_layers + 1)])
plt.title("Mean Attention Entropy by Transformer Layer and Head")
plt.xlabel("Attention Head")
plt.ylabel("Transformer Layer")
plt.tight_layout()
plt.show()

display(HTML("""
<div style="background:#ecfdf5;border-left:5px solid #10b981;padding:15px;
border-radius:8px;">
<b>Interpretation</b>
<p>Entropy varies among heads and layers, indicating that attention heads
can distribute their focus differently. Entropy alone does not identify
the semantic role or quality of a head; attention patterns must be interpreted
alongside the input and model behavior.</p>
</div>
"""))

# ---------------------------------------------------------------------
# 3.4 SINUSOIDAL POSITIONAL ENCODING
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#047857;border-bottom:2px solid #6ee7b7;padding-bottom:8px;">
3.4 Implementing Sinusoidal Positional Encoding</h2>
<p>Self-attention does not inherently encode sequence order. Sinusoidal
positional encoding adds position-dependent values to token embeddings.
Sine and cosine functions at different frequencies provide position signals.</p>
<div style="background:#ecfdf5;padding:15px;border-radius:8px;color:#064e3b;">
PE(pos, 2i) = sin(pos / 10000<sup>2i/d</sup>)<br>
PE(pos, 2i+1) = cos(pos / 10000<sup>2i/d</sup>)
</div>
"""))

def sinusoidal_positional_encoding(max_length, dimension):
    positions = np.arange(max_length)[:, np.newaxis]
    dimensions = np.arange(dimension)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (dimensions // 2)) / dimension)
    angles = positions * angle_rates
    encoding = np.zeros((max_length, dimension))
    encoding[:, 0::2] = np.sin(angles[:, 0::2])
    encoding[:, 1::2] = np.cos(angles[:, 1::2])
    return encoding

max_positions = 64
encoding_dimension = 64
sinusoidal_encoding = sinusoidal_positional_encoding(max_positions, encoding_dimension)

print("Sinusoidal Encoding Shape:", sinusoidal_encoding.shape)
print("First Position, First 10 Dimensions:", np.round(sinusoidal_encoding[0, :10], 4))
print("Second Position, First 10 Dimensions:", np.round(sinusoidal_encoding[1, :10], 4))

plt.figure(figsize=(12, 6))
sns.heatmap(sinusoidal_encoding, cmap="coolwarm", center=0)
plt.title("Sinusoidal Positional Encoding (64 Positions × 64 Dimensions)")
plt.xlabel("Embedding Dimension")
plt.ylabel("Token Position")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# 3.5 EFFECT OF POSITION ON REPRESENTATIONS
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#047857;border-bottom:2px solid #6ee7b7;padding-bottom:8px;">
3.5 Comparing Token Representations at Different Positions</h2>
<p>The same token embedding combined with different positional vectors
produces different position-aware representations. Cosine similarity is
used to compare these resulting vectors.</p>
"""))

embedding_dimension = model.config.dim
sample_token_id = tokenizer.convert_tokens_to_ids("attention")
token_embedding = model.get_input_embeddings().weight[sample_token_id].detach().cpu().numpy()

position_encoding_for_model = sinusoidal_positional_encoding(
    max_positions, embedding_dimension
)

# Use a freshly generated encoding with the model's full hidden dimension.
position_encoding_for_model = sinusoidal_positional_encoding(16, embedding_dimension)

representation_pos_0 = token_embedding + position_encoding_for_model[0]
representation_pos_5 = token_embedding + position_encoding_for_model[5]

def cosine_similarity(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else 0.0

similarity = cosine_similarity(representation_pos_0, representation_pos_5)

position_comparison = pd.DataFrame({
    "Representation": ["Token embedding only",
                       "Token + position 0",
                       "Token + position 5"],
    "Vector Dimension": [len(token_embedding),
                         len(representation_pos_0),
                         len(representation_pos_5)],
    "L2 Norm": [np.linalg.norm(token_embedding),
                np.linalg.norm(representation_pos_0),
                np.linalg.norm(representation_pos_5)]
})
display(position_comparison.style.format({"L2 Norm": "{:.4f}"}).hide(axis="index"))

print("Cosine Similarity: Same Token at Position 0 vs Position 5:",
      f"{similarity:.6f}")
print("The representations differ because positional information is added.")

# ---------------------------------------------------------------------
# 3.6 LEARNED POSITIONAL EMBEDDINGS
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#047857;border-bottom:2px solid #6ee7b7;padding-bottom:8px;">
3.6 Inspecting Learned Positional Embeddings</h2>
<p>Some Transformer architectures use learned positional embedding vectors.
These vectors are trained along with the model parameters. DistilBERT uses
position embeddings in its embedding layer, which can be inspected directly.</p>
"""))

position_embedding_weights = (
    model.embeddings.position_embeddings.weight.detach().cpu().numpy()
)

print("Learned Position Embedding Shape:", position_embedding_weights.shape)
print("First 10 Position Embeddings, First 16 Dimensions:")
display(pd.DataFrame(
    position_embedding_weights[:10, :16],
    index=[f"Position {i}" for i in range(10)],
    columns=[f"Dim {i}" for i in range(16)]
).round(4))

plt.figure(figsize=(12, 6))
sns.heatmap(position_embedding_weights[:64, :64], cmap="vlag", center=0)
plt.title("DistilBERT Learned Position Embeddings (First 64 × 64 Values)")
plt.xlabel("Embedding Dimension")
plt.ylabel("Position Index")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# 3.7 LAYERNORM VS BATCHNORM
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#047857;border-bottom:2px solid #6ee7b7;padding-bottom:8px;">
3.7 Layer Normalization vs Batch Normalization</h2>
<p>LayerNorm normalizes features within each individual sample, making it
suitable for variable-length sequence models and small batch sizes.
BatchNorm normalizes features using batch statistics and behaves differently
between training and evaluation modes.</p>
"""))

def manual_layer_norm(x, eps=1e-5):
    """Layer normalization over the final feature dimension."""
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + eps)

norm_input = np.random.randn(4, 6).astype(np.float32)

manual_ln_output = manual_layer_norm(norm_input)

torch_input = torch.tensor(norm_input)
torch_ln = nn.LayerNorm(6, elementwise_affine=False)
torch_ln_output = torch_ln(torch_input).detach().numpy()

torch_bn = nn.BatchNorm1d(6, affine=False)
torch_bn.train()
torch_bn_output = torch_bn(torch_input).detach().numpy()

normalization_df = pd.DataFrame({
    "Method": ["Input", "Manual LayerNorm", "PyTorch LayerNorm", "PyTorch BatchNorm"],
    "Overall Mean": [norm_input.mean(), manual_ln_output.mean(),
                     torch_ln_output.mean(), torch_bn_output.mean()],
    "Overall Std": [norm_input.std(), manual_ln_output.std(),
                    torch_ln_output.std(), torch_bn_output.std()],
    "Per-Sample Mean Range": [
        f"{norm_input.mean(axis=1).min():.3f} to {norm_input.mean(axis=1).max():.3f}",
        f"{manual_ln_output.mean(axis=1).min():.3f} to {manual_ln_output.mean(axis=1).max():.3f}",
        f"{torch_ln_output.mean(axis=1).min():.3f} to {torch_ln_output.mean(axis=1).max():.3f}",
        f"{torch_bn_output.mean(axis=1).min():.3f} to {torch_bn_output.mean(axis=1).max():.3f}"
    ]
})
display(normalization_df.style.format({
    "Overall Mean": "{:.4f}",
    "Overall Std": "{:.4f}"
}).hide(axis="index"))

print("Maximum difference between manual LayerNorm and PyTorch LayerNorm:",
      f"{np.max(np.abs(manual_ln_output - torch_ln_output)):.8f}")

assert np.allclose(manual_ln_output, torch_ln_output, atol=1e-5)
print("Validation: Manual LayerNorm matches PyTorch LayerNorm.")

# Visual comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.heatmap(manual_ln_output, ax=axes[0], cmap="vlag", center=0, cbar=False)
axes[0].set_title("Manual LayerNorm")
sns.heatmap(torch_ln_output, ax=axes[1], cmap="vlag", center=0, cbar=False)
axes[1].set_title("PyTorch LayerNorm")
sns.heatmap(torch_bn_output, ax=axes[2], cmap="vlag", center=0, cbar=False)
axes[2].set_title("PyTorch BatchNorm")
for ax in axes:
    ax.set_xlabel("Feature")
    ax.set_ylabel("Sample")
plt.tight_layout()
plt.show()

display(HTML("""
<div style="background:#ecfdf5;border-left:5px solid #10b981;padding:15px;
border-radius:8px;">
<b>Conclusion</b>
<p>LayerNorm normalizes each sample across its feature dimensions and is
well suited to Transformer representations. BatchNorm uses batch-level
feature statistics, so its output depends on the batch and its operating
mode. The manual LayerNorm implementation matches PyTorch LayerNorm within
numerical tolerance.</p>
</div>
"""))

# ---------------------------------------------------------------------
# TASK 3 SUMMARY
# ---------------------------------------------------------------------

display(HTML("""
<div style="background:linear-gradient(135deg,#064e3b,#047857);color:white;
padding:25px;border-radius:12px;font-family:Arial,sans-serif;margin-top:20px;">
<h2 style="text-align:center;">TASK 3 COMPLETED SUCCESSFULLY</h2>
<hr style="border:1px solid #6ee7b7;">
<h3>Learning Outcomes</h3>
<ul>
<li>Inspected DistilBERT multi-head attention architecture and tensor shapes.</li>
<li>Extracted real attention maps and calculated entropy per head.</li>
<li>Visualized attention entropy across layers and heads.</li>
<li>Implemented and visualized sinusoidal positional encoding.</li>
<li>Demonstrated how positional information changes token representations.</li>
<li>Inspected learned positional embeddings from DistilBERT.</li>
<li>Implemented LayerNorm manually and verified it against PyTorch.</li>
<li>Compared LayerNorm and BatchNorm behavior.</li>
</ul>
<p style="text-align:center;color:#a7f3d0;">Deep Learning Practical 6 | Task 3</p>
</div>
"""))

print("\\n" + "=" * 70)
print("TASK 3: MULTI-HEAD ATTENTION & POSITIONAL ENCODING")
print("ALL SECTIONS EXECUTED SUCCESSFULLY")
print("=" * 70)


# In[17]:


# =====================================================================
# DEEP LEARNING PRACTICAL 6
# TASK 4: TRANSFORMER ENCODER ARCHITECTURE & MASKED SELF-ATTENTION
# DistilBERT • Encoder Parameters • Fill-Mask • Bidirectional Attention
# Causal Mask • GPT-2 • Padding Mask vs Causal Mask
# =====================================================================


# ---------------------------------------------------------------------
# SECTION 1: PROFESSIONAL TASK INTRODUCTION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#0f172a,#1e3a8a,#2563eb);
    color:white;
    padding:35px;
    border-radius:18px;
    font-family:Arial,sans-serif;
    margin-bottom:25px;
">

    <h1 style="text-align:center;font-size:32px;">
        TASK 4: TRANSFORMER ENCODER & MASKED SELF-ATTENTION
    </h1>

    <h3 style="text-align:center;color:#bfdbfe;">
        Encoder Architecture • Parameters • Attention Masks • GPT-2
    </h3>

    <hr style="border:1px solid #93c5fd;">

    <h3>Objective</h3>

    <p>
        Describe and inspect the Transformer encoder architecture,
        verify masked language modelling using a pretrained encoder,
        investigate bidirectional attention, implement causal masking,
        and compare padding masks with causal masks.
    </p>

    <h3>Practical Activities</h3>

    <ul>
        <li>Understand the complete Transformer encoder pipeline.</li>
        <li>Inspect the real DistilBERT encoder architecture.</li>
        <li>Identify model parameters, shapes and components.</li>
        <li>Generate masked-token predictions using an encoder model.</li>
        <li>Visualize bidirectional encoder attention.</li>
        <li>Implement a causal attention mask from scratch.</li>
        <li>Inspect causal masking in a pretrained GPT-2 decoder.</li>
        <li>Compare padding masks and causal masks.</li>
    </ul>

    <hr style="border:1px solid #93c5fd;">

    <p style="text-align:center;">
        <b>Deep Learning Practical 6 | Task 4</b>
    </p>

</div>
"""))

# ---------------------------------------------------------------------
# SECTION 2: 4.1 TRANSFORMER ENCODER ARCHITECTURE
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
4.1 Transformer Encoder Architecture
</h2>

<p>
The Transformer encoder converts an input sequence into contextual
representations. Each token representation can incorporate information
from other tokens in the sequence using self-attention.
</p>

<div style="
    background:#eff6ff;
    border:1px solid #bfdbfe;
    padding:22px;
    border-radius:12px;
    text-align:center;
    font-family:Arial,sans-serif;
">

    <div style="background:#dbeafe;padding:12px;border-radius:8px;">
        <b>Input Tokens</b><br>
        Word Pieces / Token IDs
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#bfdbfe;padding:12px;border-radius:8px;">
        <b>Token Embeddings + Positional Information</b>
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#93c5fd;padding:12px;border-radius:8px;">
        <b>Multi-Head Self-Attention</b><br>
        Contextual information from the sequence
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#dbeafe;padding:12px;border-radius:8px;">
        <b>Residual Connection + Layer Normalization</b>
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#93c5fd;padding:12px;border-radius:8px;">
        <b>Feed-Forward Neural Network</b><br>
        Feature transformation
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#dbeafe;padding:12px;border-radius:8px;">
        <b>Residual Connection + Layer Normalization</b>
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#1e40af;color:white;padding:15px;border-radius:8px;">
        <b>Contextual Encoder Output</b>
    </div>

</div>

<p>
The encoder block is repeated multiple times. DistilBERT contains
six Transformer encoder layers. Its attention is bidirectional,
allowing tokens to attend to both preceding and following tokens
subject to the attention mask.
</p>
"""))

# ---------------------------------------------------------------------
# SECTION 3: 4.2 INSPECT THE REAL DISTILBERT ENCODER
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
4.2 Print and Inspect the Real Encoder
</h2>

<p>
A pretrained DistilBERT model is loaded to examine its actual
architecture, encoder blocks and attention configuration.
</p>
"""))

DISTILBERT_MODEL_ID = "distilbert/distilbert-base-uncased"

encoder_tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_MODEL_ID)

encoder_model = AutoModel.from_pretrained(
    DISTILBERT_MODEL_ID,
    output_attentions=True,
    attn_implementation="eager"
)

encoder_model.eval()

encoder_config = encoder_model.config

encoder_architecture = pd.DataFrame({
    "Property": [
        "Model Architecture",
        "Transformer Layers",
        "Hidden Dimension",
        "Attention Heads",
        "Dimension per Head",
        "Feed-Forward Dimension",
        "Vocabulary Size",
        "Maximum Position Embeddings"
    ],
    "Value": [
        encoder_model.__class__.__name__,
        encoder_config.n_layers,
        encoder_config.dim,
        encoder_config.n_heads,
        encoder_config.dim // encoder_config.n_heads,
        encoder_config.hidden_dim,
        encoder_config.vocab_size,
        encoder_config.max_position_embeddings
    ]
})

display(encoder_architecture)

print("\nREAL DISTILBERT ENCODER STRUCTURE")
print("=" * 80)
print(encoder_model.transformer)

assert encoder_config.dim % encoder_config.n_heads == 0

print("\nArchitecture validation:")
print("Hidden dimension divides evenly across attention heads.")
print("Dimension per head:", encoder_config.dim // encoder_config.n_heads)

# ---------------------------------------------------------------------
# SECTION 4: 4.3 PARAMETER INVENTORY
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
4.3 Where Do the Model Parameters Live?
</h2>

<p>
The parameter inventory identifies the tensors that make up
the pretrained encoder. Parameter counts are calculated directly
from the model rather than estimated.
</p>
"""))

parameter_records = []

for parameter_name, parameter in encoder_model.named_parameters():

    if parameter_name.startswith("embeddings"):
        component = "Embeddings"

    elif "attention" in parameter_name:
        component = "Self-Attention"

    elif "ffn" in parameter_name:
        component = "Feed-Forward Network"

    elif "sa_layer_norm" in parameter_name or "output_layer_norm" in parameter_name:
        component = "Layer Normalization"

    else:
        component = "Other / Model Component"

    parameter_records.append({
        "Parameter Name": parameter_name,
        "Shape": str(tuple(parameter.shape)),
        "Parameter Count": parameter.numel(),
        "Component": component
    })

parameter_df = pd.DataFrame(parameter_records)

display(parameter_df)

total_parameters = sum(p.numel() for p in encoder_model.parameters())
trainable_parameters = sum(
    p.numel() for p in encoder_model.parameters() if p.requires_grad
)

print("\nPARAMETER SUMMARY")
print("=" * 70)
print(f"Total Parameters      : {total_parameters:,}")
print(f"Trainable Parameters  : {trainable_parameters:,}")
print(f"Parameter Tensors     : {len(parameter_df):,}")

component_counts = (
    parameter_df.groupby("Component")["Parameter Count"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 5))
component_counts.plot(kind="bar", color="#3b82f6")

plt.title("DistilBERT Parameter Distribution by Component", fontsize=14)
plt.xlabel("Model Component")
plt.ylabel("Number of Parameters")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# SECTION 5: 4.4 ENCODER FILL-MASK DEMONSTRATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
4.4 Use the Encoder Fill-Mask
</h2>

<p>
Masked Language Modelling hides a token from the input and asks
the model to predict a suitable replacement. BERT-style encoders
use information from both left and right context.
</p>
"""))

fill_mask_model_id = "distilbert/distilbert-base-uncased"

fill_mask_pipeline = pipeline(
    "fill-mask",
    model=fill_mask_model_id,
    tokenizer=fill_mask_model_id
)

masked_sentence = "The capital of France is [MASK]."

fill_mask_results = fill_mask_pipeline(
    masked_sentence,
    top_k=5
)

print("Input Sentence:")
print(masked_sentence)

print("\nTop Masked Token Predictions:")
fill_mask_df = pd.DataFrame([
    {
        "Predicted Token": result["token_str"].strip(),
        "Confidence": result["score"]
    }
    for result in fill_mask_results
])

display(fill_mask_df)

plt.figure(figsize=(9, 4))

plt.bar(
    fill_mask_df["Predicted Token"],
    fill_mask_df["Confidence"],
    color="#2563eb"
)

plt.title("DistilBERT Fill-Mask Prediction Confidence")
plt.xlabel("Predicted Token")
plt.ylabel("Probability")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# SECTION 6: 4.5 BIDIRECTIONAL ATTENTION HEATMAP
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
4.5 Bidirectional Encoder Attention Heatmap
</h2>

<p>
The attention map illustrates how a token distributes attention
across the input sequence. Encoder self-attention can use context
from both earlier and later tokens, unlike a causal decoder.
</p>
"""))

attention_text = "The transformer understands words using context."

attention_inputs = encoder_tokenizer(
    attention_text,
    return_tensors="pt"
)

with torch.no_grad():
    encoder_outputs = encoder_model(
        **attention_inputs,
        output_attentions=True
    )

attention_tokens = encoder_tokenizer.convert_ids_to_tokens(
    attention_inputs["input_ids"][0]
)

first_layer_attention = (
    encoder_outputs.attentions[0][0, 0]
    .cpu()
    .numpy()
)

attention_df = pd.DataFrame(
    first_layer_attention,
    index=attention_tokens,
    columns=attention_tokens
)

print("Input Text:", attention_text)
print("Tokens:", attention_tokens)
print("Attention Tensor Shape:", tuple(encoder_outputs.attentions[0].shape))
print("\nLayer 1, Head 1 Attention Matrix:")

display(attention_df.round(4))

plt.figure(figsize=(12, 8))

sns.heatmap(
    attention_df,
    cmap="Blues",
    annot=True,
    fmt=".2f",
    linewidths=0.3
)

plt.title("DistilBERT Layer 1 — Head 1 Bidirectional Attention")
plt.xlabel("Key Tokens")
plt.ylabel("Query Tokens")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# SECTION 7: 4.6 CAUSAL MASK FROM SCRATCH
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
4.6 Implement a Causal Mask from Scratch
</h2>

<p>
A causal mask prevents a token from attending to future tokens.
This is essential for autoregressive generation because each
position must predict using only the tokens available so far.
</p>

<p>
The mask is applied to attention scores before softmax.
Future positions receive negative infinity, making their
softmax probability zero.
</p>
"""))

causal_sequence = ["I", "love", "deep", "learning"]

sequence_length = len(causal_sequence)

causal_mask = np.tril(
    np.ones((sequence_length, sequence_length))
)

causal_scores = np.array([
    [1.2, 0.8, 1.5, 0.7],
    [0.4, 1.4, 0.9, 1.1],
    [0.6, 1.0, 1.8, 1.2],
    [0.5, 0.9, 1.3, 1.7]
], dtype=float)

masked_scores = np.where(
    causal_mask == 1,
    causal_scores,
    -np.inf
)

def stable_softmax_numpy(values, axis=-1):

    maximum = np.max(values, axis=axis, keepdims=True)

    exponentials = np.exp(values - maximum)

    return exponentials / np.sum(
        exponentials,
        axis=axis,
        keepdims=True
    )

causal_attention_weights = stable_softmax_numpy(
    masked_scores,
    axis=-1
)

print("Token Sequence:")
print(causal_sequence)

print("\nCausal Mask (1 = Allowed, 0 = Future Position Blocked):")
display(pd.DataFrame(
    causal_mask,
    index=causal_sequence,
    columns=causal_sequence
))

print("\nOriginal Attention Scores:")
display(pd.DataFrame(
    causal_scores,
    index=causal_sequence,
    columns=causal_sequence
))

print("\nScores After Applying Causal Mask:")
display(pd.DataFrame(
    masked_scores,
    index=causal_sequence,
    columns=causal_sequence
))

print("\nFinal Causal Attention Weights:")
display(pd.DataFrame(
    causal_attention_weights,
    index=causal_sequence,
    columns=causal_sequence
).round(4))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

sns.heatmap(
    causal_mask,
    annot=True,
    cmap="Blues",
    cbar=False,
    xticklabels=causal_sequence,
    yticklabels=causal_sequence,
    ax=axes[0]
)

axes[0].set_title("Causal Mask")

sns.heatmap(
    masked_scores,
    annot=True,
    cmap="coolwarm",
    xticklabels=causal_sequence,
    yticklabels=causal_sequence,
    ax=axes[1]
)

axes[1].set_title("Masked Attention Scores")

sns.heatmap(
    causal_attention_weights,
    annot=True,
    fmt=".3f",
    cmap="Greens",
    xticklabels=causal_sequence,
    yticklabels=causal_sequence,
    ax=axes[2]
)

axes[2].set_title("Final Causal Attention Weights")

for axis in axes:
    axis.set_xlabel("Key Tokens")
    axis.set_ylabel("Query Tokens")

plt.tight_layout()
plt.show()

# Validation: Future-token probabilities must be zero.
future_positions = np.triu(
    causal_attention_weights,
    k=1
)

assert np.allclose(future_positions, 0.0)

print("\nCausal mask validation: PASS")
print("Future-token attention probabilities are exactly zero.")

# ---------------------------------------------------------------------
# SECTION 8: 4.7 CAUSAL MASK IN A REAL GPT-2 DECODER
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
4.7 Causal Masking in a Real GPT-2 Decoder
</h2>

<p>
GPT-2 is an autoregressive Transformer decoder. Its attention
mechanism uses causal masking so each token can only attend
to itself and preceding tokens during generation.
</p>
"""))

GPT2_MODEL_ID = "openai-community/gpt2"

gpt2_tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL_ID)

gpt2_model = AutoModelForCausalLM.from_pretrained(
    GPT2_MODEL_ID,
    attn_implementation="eager"
)

gpt2_model.eval()

gpt2_config = gpt2_model.config

gpt2_architecture_df = pd.DataFrame({
    "Property": [
        "Model",
        "Architecture",
        "Transformer Layers",
        "Hidden Dimension",
        "Attention Heads",
        "Dimension per Head",
        "Vocabulary Size",
        "Maximum Position Embeddings",
        "Causal Language Modeling"
    ],
    "Value": [
        gpt2_model.__class__.__name__,
        gpt2_config.model_type,
        gpt2_config.n_layer,
        gpt2_config.n_embd,
        gpt2_config.n_head,
        gpt2_config.n_embd // gpt2_config.n_head,
        gpt2_config.vocab_size,
        gpt2_config.n_positions,
        True
    ]
})

display(gpt2_architecture_df)

gpt2_prompt = "Transformers are powerful models because"

gpt2_inputs = gpt2_tokenizer(
    gpt2_prompt,
    return_tensors="pt"
)

with torch.no_grad():
    gpt2_outputs = gpt2_model(
        **gpt2_inputs,
        output_attentions=True
    )

gpt2_attention = gpt2_outputs.attentions[0][0, 0].cpu().numpy()

gpt2_tokens = gpt2_tokenizer.convert_ids_to_tokens(
    gpt2_inputs["input_ids"][0]
)

print("GPT-2 Prompt:")
print(gpt2_prompt)

print("\nGPT-2 Token Sequence:")
print(gpt2_tokens)

print("\nGPT-2 First Layer Attention Shape:")
print(tuple(gpt2_outputs.attentions[0].shape))

gpt2_attention_df = pd.DataFrame(
    gpt2_attention,
    index=gpt2_tokens,
    columns=gpt2_tokens
)

display(gpt2_attention_df.round(4))

plt.figure(figsize=(10, 7))

sns.heatmap(
    gpt2_attention_df,
    cmap="Purples",
    annot=True,
    fmt=".2f"
)

plt.title("GPT-2 Layer 1 — Head 1 Causal Attention")
plt.xlabel("Key Tokens")
plt.ylabel("Query Tokens")
plt.tight_layout()
plt.show()

gpt2_attention_upper = np.triu(
    gpt2_attention,
    k=1
)

assert np.allclose(gpt2_attention_upper, 0.0, atol=1e-6)

print("\nGPT-2 Causal Attention Validation: PASS")
print("Future token attention is blocked by the causal mask.")

# ---------------------------------------------------------------------
# SECTION 9: 4.8 PADDING MASK VS CAUSAL MASK
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
4.8 Padding Mask vs Causal Mask
</h2>

<p>
Padding masks prevent the model from attending to artificial padding
tokens added to shorter sequences in a batch. Causal masks prevent
a token from attending to future sequence positions.
</p>
"""))

padding_tokens = ["I", "like", "AI", "[PAD]", "[PAD]"]

padding_attention_mask = np.array([
    1, 1, 1, 0, 0
])

padding_mask_matrix = np.tile(
    padding_attention_mask,
    (len(padding_tokens), 1)
)

padding_mask_df = pd.DataFrame(
    padding_mask_matrix,
    index=padding_tokens,
    columns=padding_tokens
)

print("Padding Mask Example:")
display(padding_mask_df)

causal_comparison_df = pd.DataFrame({
    "Feature": [
        "Purpose",
        "Main Restriction",
        "Typical Shape",
        "Common Usage",
        "Effect"
    ],
    "Padding Mask": [
        "Ignore padded tokens",
        "Blocks padded key positions",
        "Usually (Batch, Sequence Length)",
        "Encoder and decoder input batching",
        "Prevents padding from influencing real tokens"
    ],
    "Causal Mask": [
        "Prevent future-token access",
        "Blocks future sequence positions",
        "(Sequence Length, Sequence Length)",
        "Autoregressive decoder models",
        "Enforces left-to-right generation"
    ]
})

display(causal_comparison_df)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(
    padding_mask_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    xticklabels=padding_tokens,
    yticklabels=padding_tokens,
    ax=axes[0]
)

axes[0].set_title("Padding Mask")
axes[0].set_xlabel("Key Positions")
axes[0].set_ylabel("Query Positions")

sns.heatmap(
    causal_mask.astype(int),
    annot=True,
    fmt="d",
    cmap="Oranges",
    cbar=False,
    xticklabels=causal_sequence,
    yticklabels=causal_sequence,
    ax=axes[1]
)

axes[1].set_title("Causal Mask")
axes[1].set_xlabel("Key Positions")
axes[1].set_ylabel("Query Positions")

plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# SECTION 10: RESULTS, ANALYSIS & CONCLUSION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#0f172a,#1e3a8a);
    color:white;
    padding:30px;
    border-radius:15px;
    font-family:Arial,sans-serif;
">

    <h2 style="text-align:center;color:#bfdbfe;">
        TASK 4: RESULTS & ANALYSIS
    </h2>

    <hr style="border:1px solid #93c5fd;">

    <h3>Key Observations</h3>

    <ul>
        <li>
            DistilBERT uses a stacked Transformer encoder architecture
            with multi-head self-attention and feed-forward networks.
        </li>

        <li>
            Encoder self-attention is bidirectional and can use
            information from both sides of a token.
        </li>

        <li>
            Masked Language Modelling predicts a hidden token using
            its surrounding context.
        </li>

        <li>
            Causal masking blocks future tokens by replacing their
            attention scores with negative infinity before softmax.
        </li>

        <li>
            GPT-2 uses causal attention to support autoregressive
            text generation.
        </li>

        <li>
            Padding masks exclude artificial padding tokens, whereas
            causal masks restrict access to future positions.
        </li>
    </ul>

    <h3>Conclusion</h3>

    <p>
        This practical examined the Transformer encoder architecture
        using pretrained DistilBERT and investigated masked language
        modelling and bidirectional attention. A causal mask was
        implemented from scratch and verified to assign zero attention
        probability to future positions. GPT-2 was inspected as a
        real autoregressive decoder, and padding masks were compared
        with causal masks to understand their different purposes.
    </p>

    <hr style="border:1px solid #93c5fd;">

    <h3>Learning Outcomes</h3>

    <ul>
        <li>Inspected Transformer encoder architecture and parameters.</li>
        <li>Explored model parameter shapes and component distribution.</li>
        <li>Generated masked-token predictions using DistilBERT.</li>
        <li>Visualized bidirectional encoder attention.</li>
        <li>Implemented and validated causal attention masking.</li>
        <li>Inspected causal attention in GPT-2.</li>
        <li>Compared padding masks with causal masks.</li>
    </ul>

    <p style="text-align:center;font-size:18px;">
        <b>TASK 4 COMPLETED SUCCESSFULLY</b>
    </p>

    <p style="text-align:center;">
        Deep Learning Practical 6 | Transformer Encoder & Masked Self-Attention
    </p>

</div>
"""))

print("\n" + "=" * 75)
print("TASK 4: TRANSFORMER ENCODER & MASKED SELF-ATTENTION")
print("ALL SECTIONS EXECUTED SUCCESSFULLY")
print("=" * 75)


# In[21]:


# =====================================================================
# DEEP LEARNING PRACTICAL 6
# TASK 5: TRANSFORMER DECODER ARCHITECTURE & CROSS-ATTENTION
# T5-Small • Cross-Attention • Greedy Decoding • Generation Strategies
# KV Cache • Encoder-Decoder vs Decoder-Only Models
# =====================================================================


# ---------------------------------------------------------------------
# SECTION 1: PROFESSIONAL TASK INTRODUCTION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#0f172a,#1e3a8a,#2563eb);
    color:white;
    padding:35px;
    border-radius:18px;
    font-family:Arial,sans-serif;
    margin-bottom:25px;
">

    <h1 style="text-align:center;font-size:32px;">
        TASK 5: TRANSFORMER DECODER & CROSS-ATTENTION
    </h1>

    <h3 style="text-align:center;color:#bfdbfe;">
        Decoder Architecture • Cross-Attention • Text Generation • KV Cache
    </h3>

    <hr style="border:1px solid #93c5fd;">

    <h3>Objective</h3>

    <p>
        Understand the Transformer decoder architecture, investigate
        cross-attention in encoder-decoder models, perform autoregressive
        text generation, compare decoding strategies, and examine the
        effect of KV caching on inference performance.
    </p>

    <h3>Practical Activities</h3>

    <ul>
        <li>Understand the complete Transformer decoder architecture.</li>
        <li>Differentiate self-attention and cross-attention.</li>
        <li>Perform English-to-French translation using T5-Small.</li>
        <li>Extract and visualize cross-attention weights.</li>
        <li>Implement manual greedy decoding using GPT-2.</li>
        <li>Compare greedy, beam search, top-k, top-p and temperature sampling.</li>
        <li>Measure generation time with and without KV caching.</li>
        <li>Compare DistilBERT, GPT-2 and T5-Small architectures.</li>
    </ul>

    <hr style="border:1px solid #93c5fd;">

    <p style="text-align:center;">
        <b>Deep Learning Practical 6 | Task 5</b>
    </p>

</div>
"""))


# ---------------------------------------------------------------------
# SECTION 2: 5.1 TRANSFORMER DECODER ARCHITECTURE
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
5.1 Transformer Decoder Architecture
</h2>

<p>
The Transformer decoder generates output tokens sequentially.
In an encoder-decoder Transformer, the decoder uses masked
self-attention to process generated tokens and cross-attention
to obtain information from the encoder output.
</p>

<p>
Each decoder block contains attention mechanisms, a feed-forward
network, residual connections and layer normalization.
</p>

<div style="
    background:#eff6ff;
    border:1px solid #bfdbfe;
    padding:22px;
    border-radius:12px;
    text-align:center;
    font-family:Arial,sans-serif;
">

    <div style="background:#dbeafe;padding:12px;border-radius:8px;">
        <b>Encoder Output</b><br>
        Contextual Representations of Input Tokens
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#bfdbfe;padding:12px;border-radius:8px;">
        <b>Decoder Input Tokens + Positional Information</b>
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#93c5fd;padding:12px;border-radius:8px;">
        <b>Masked Multi-Head Self-Attention</b><br>
        Attend only to previous and current decoder tokens
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#dbeafe;padding:12px;border-radius:8px;">
        <b>Residual Connection + Layer Normalization</b>
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#93c5fd;padding:12px;border-radius:8px;">
        <b>Encoder-Decoder Cross-Attention</b><br>
        Decoder Queries attend to Encoder Keys and Values
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#dbeafe;padding:12px;border-radius:8px;">
        <b>Residual Connection + Layer Normalization</b>
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#93c5fd;padding:12px;border-radius:8px;">
        <b>Feed-Forward Neural Network</b><br>
        Feature Transformation
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#dbeafe;padding:12px;border-radius:8px;">
        <b>Residual Connection + Layer Normalization</b>
    </div>

    <div style="font-size:24px;color:#1d4ed8;">↓</div>

    <div style="background:#1e40af;color:white;padding:15px;border-radius:8px;">
        <b>Output Projection + Softmax</b><br>
        Next Token Probability Distribution
    </div>

</div>

<p>
Masked self-attention controls access to decoder tokens.
Cross-attention connects the decoder to the encoder output.
The final projection produces probabilities for the next token.
</p>
"""))


# ---------------------------------------------------------------------
# SECTION 3: 5.2 SELF-ATTENTION VS CROSS-ATTENTION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
5.2 Self-Attention vs Cross-Attention
</h2>

<p>
Self-attention calculates Query, Key and Value representations
from the same sequence. Cross-attention uses decoder representations
to create Queries and encoder representations to create Keys and Values.
</p>
"""))

attention_comparison_df = pd.DataFrame({
    "Feature": [
        "Query Source",
        "Key Source",
        "Value Source",
        "Attention Target",
        "Purpose",
        "Common Usage"
    ],

    "Self-Attention": [
        "Same sequence",
        "Same sequence",
        "Same sequence",
        "Tokens within the same sequence",
        "Build contextual representations",
        "Encoder and decoder blocks"
    ],

    "Cross-Attention": [
        "Decoder sequence",
        "Encoder output",
        "Encoder output",
        "Input sequence representations",
        "Connect decoder output to encoder information",
        "Encoder-decoder Transformer models"
    ]
})

display(attention_comparison_df)

display(HTML("""
<div style="
    background:#eff6ff;
    border-left:5px solid #2563eb;
    padding:18px;
    border-radius:8px;
">

<b>Key Concept:</b>

<p>
In cross-attention, decoder Query vectors attend to encoder
Key and Value vectors. This allows the decoder to use relevant
information from the input sequence while generating output tokens.
</p>

</div>
"""))


# ---------------------------------------------------------------------
# SECTION 4: 5.3 ENGLISH-TO-FRENCH TRANSLATION USING T5-SMALL
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
5.3 Run an Encoder-Decoder Model for Translation
</h2>

<p>
T5-Small is an encoder-decoder Transformer model. The encoder
processes the source sentence and the decoder generates the
translated sentence autoregressively.
</p>

<p>
The following experiment translates three English sentences
into French using a pretrained T5-Small model.
</p>
"""))

T5_MODEL_ID = "t5-small"

t5_tokenizer = AutoTokenizer.from_pretrained(T5_MODEL_ID)

# Use eager attention because Transformers SDPA does not return
# attention weights when output_attentions=True is requested.
t5_model = AutoModelForSeq2SeqLM.from_pretrained(
    T5_MODEL_ID,
    attn_implementation="eager"
)

t5_model.eval()

translation_sentences = [
    "The weather is beautiful today.",
    "Artificial intelligence is changing the world.",
    "I am learning deep learning and neural networks."
]

translation_records = []

for sentence in translation_sentences:

    translation_input = "translate English to French: " + sentence

    t5_inputs = t5_tokenizer(
        translation_input,
        return_tensors="pt",
        truncation=True
    )

    with torch.no_grad():

        t5_generated_ids = t5_model.generate(
            **t5_inputs,
            max_new_tokens=50,
            num_beams=4,
            early_stopping=True
        )

    translated_sentence = t5_tokenizer.decode(
        t5_generated_ids[0],
        skip_special_tokens=True
    )

    translation_records.append({
        "English Input": sentence,
        "French Translation": translated_sentence
    })

translation_df = pd.DataFrame(translation_records)

print("\nT5-SMALL TRANSLATION RESULTS")
print("=" * 80)

display(translation_df)

print("\nTranslation Experiment Completed.")


# ---------------------------------------------------------------------
# SECTION 5: 5.4 EXTRACT AND VISUALIZE CROSS-ATTENTION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
5.4 Extract and Visualize Cross-Attention Weights
</h2>

<p>
Cross-attention weights indicate how decoder positions distribute
attention across encoder input tokens. A larger attention weight
indicates a stronger attention connection for that query-head pair.
</p>

<p>
The final decoder layer's cross-attention weights are extracted
from T5-Small and averaged across attention heads for visualization.
</p>
"""))

# Request attention weights in the forward pass.
# The model was loaded with attn_implementation="eager" above,
# so cross-attention weights can be returned by Transformers.

cross_attention_sentence = "The student is reading a book."

cross_attention_input = (
    "translate English to French: " + cross_attention_sentence
)

cross_attention_inputs = t5_tokenizer(
    cross_attention_input,
    return_tensors="pt"
)

decoder_sentence = "The student reads a book."

decoder_inputs = t5_tokenizer(
    decoder_sentence,
    return_tensors="pt"
)

decoder_input_ids = t5_model._shift_right(
    decoder_inputs["input_ids"]
)

with torch.no_grad():

    cross_attention_outputs = t5_model(
        input_ids=cross_attention_inputs["input_ids"],
        attention_mask=cross_attention_inputs["attention_mask"],
        decoder_input_ids=decoder_input_ids,
        output_attentions=True,
        return_dict=True
    )

# Inspect returned attention information
print("Encoder Self-Attention Layers:",
      len(cross_attention_outputs.encoder_attentions or ()))

print("Decoder Self-Attention Layers:",
      len(cross_attention_outputs.decoder_attentions or ()))

print("Cross-Attention Layers:",
      len(cross_attention_outputs.cross_attentions or ()))

# Extract cross-attention safely
if not cross_attention_outputs.cross_attentions:

    raise RuntimeError(
        "Cross-attention was not returned. "
        "Check the Transformers version and model configuration."
    )

cross_attention_tensor = (
    cross_attention_outputs.cross_attentions[-1]
)

# Shape: Batch × Heads × Decoder Tokens × Encoder Tokens
cross_attention_matrix = (
    cross_attention_tensor[0]
    .mean(dim=0)
    .cpu()
    .numpy()
)

encoder_attention_tokens = t5_tokenizer.convert_ids_to_tokens(
    cross_attention_inputs["input_ids"][0]
)

decoder_attention_tokens = t5_tokenizer.convert_ids_to_tokens(
    decoder_input_ids[0]
)

# Match token labels to extracted attention matrix dimensions
decoder_attention_tokens = decoder_attention_tokens[
    :cross_attention_matrix.shape[0]
]

encoder_attention_tokens = encoder_attention_tokens[
    :cross_attention_matrix.shape[1]
]

cross_attention_df = pd.DataFrame(
    cross_attention_matrix,
    index=decoder_attention_tokens,
    columns=encoder_attention_tokens
)

print("\nCross-Attention Tensor Shape:")
print(tuple(cross_attention_tensor.shape))

print("\nEncoder Tokens:")
print(encoder_attention_tokens)

print("\nDecoder Tokens:")
print(decoder_attention_tokens)

print("\nAverage Cross-Attention Matrix:")
display(cross_attention_df.round(4))

plt.figure(figsize=(14, 7))

sns.heatmap(
    cross_attention_df,
    cmap="Blues",
    annot=True,
    fmt=".2f",
    linewidths=0.3
)

plt.title("T5-Small Cross-Attention — Decoder Tokens vs Encoder Tokens")
plt.xlabel("Encoder Input Tokens (Keys / Values)")
plt.ylabel("Decoder Tokens (Queries)")
plt.tight_layout()
plt.show()

print("\nCross-Attention Visualization Completed.")
# ---------------------------------------------------------------------
# SECTION 6: 5.5 MANUAL GREEDY DECODING USING GPT-2
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
5.5 Implement Manual Greedy Decoding Using GPT-2
</h2>

<p>
Greedy decoding selects the token with the highest probability
at each generation step. The selected token is appended to the
input sequence and the model predicts the next token again.
</p>

<p>
This experiment demonstrates autoregressive generation by
manually selecting the next token using Argmax.
</p>
"""))

GPT2_MODEL_ID = "openai-community/gpt2"

gpt2_tokenizer = AutoTokenizer.from_pretrained(
    GPT2_MODEL_ID
)

gpt2_model = AutoModelForCausalLM.from_pretrained(
    GPT2_MODEL_ID
)

gpt2_model.eval()

gpt2_prompt = "Artificial intelligence is"

gpt2_input_ids = gpt2_tokenizer(
    gpt2_prompt,
    return_tensors="pt"
)["input_ids"]

manual_generated_ids = gpt2_input_ids.clone()

manual_generation_records = []

MAX_GREEDY_TOKENS = 15

with torch.no_grad():

    for step in range(MAX_GREEDY_TOKENS):

        gpt2_outputs = gpt2_model(
            input_ids=manual_generated_ids
        )

        next_token_logits = gpt2_outputs.logits[:, -1, :]

        next_token_probabilities = torch.softmax(
            next_token_logits,
            dim=-1
        )

        next_token_id = torch.argmax(
            next_token_probabilities,
            dim=-1,
            keepdim=True
        )

        next_token_probability = torch.max(
            next_token_probabilities,
            dim=-1
        ).values.item()

        next_token_text = gpt2_tokenizer.decode(
            next_token_id[0]
        )

        manual_generation_records.append({
            "Step": step + 1,
            "Token ID": next_token_id.item(),
            "Generated Token": repr(next_token_text),
            "Selected Probability": round(
                next_token_probability,
                6
            )
        })

        manual_generated_ids = torch.cat(
            [manual_generated_ids, next_token_id],
            dim=-1
        )

        if next_token_id.item() == gpt2_tokenizer.eos_token_id:
            break

manual_greedy_text = gpt2_tokenizer.decode(
    manual_generated_ids[0],
    skip_special_tokens=True
)

manual_greedy_df = pd.DataFrame(
    manual_generation_records
)

print("\nGPT-2 MANUAL GREEDY DECODING")
print("=" * 80)

print("\nPrompt:")
print(gpt2_prompt)

print("\nToken-by-Token Generation:")
display(manual_greedy_df)

print("\nFinal Generated Text:")
print(manual_greedy_text)

print("\nManual Greedy Decoding Completed.")


# ---------------------------------------------------------------------
# SECTION 7: 5.6 COMPARISON OF DECODING STRATEGIES
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
5.6 Compare Different Decoding Strategies
</h2>

<p>
Different decoding strategies select the next token differently.
Greedy decoding selects the highest probability token, beam search
explores multiple candidate sequences, and sampling methods introduce
controlled randomness into generation.
</p>

<p>
The same GPT-2 prompt is used to compare the generated output
from each decoding strategy.
</p>
"""))

decoding_prompt = "Deep learning is a field of artificial intelligence that"

decoding_inputs = gpt2_tokenizer(
    decoding_prompt,
    return_tensors="pt"
)

decoding_strategies = [
    {
        "Strategy": "Greedy",
        "Parameters": "num_beams=1, do_sample=False",
        "Settings": {
            "num_beams": 1,
            "do_sample": False
        }
    },

    {
        "Strategy": "Beam Search",
        "Parameters": "num_beams=4, do_sample=False",
        "Settings": {
            "num_beams": 4,
            "do_sample": False,
            "early_stopping": True
        }
    },

    {
        "Strategy": "Top-k Sampling",
        "Parameters": "top_k=50, temperature=1.0",
        "Settings": {
            "do_sample": True,
            "top_k": 50,
            "top_p": 1.0,
            "temperature": 1.0
        }
    },

    {
        "Strategy": "Top-p Sampling",
        "Parameters": "top_p=0.90, temperature=1.0",
        "Settings": {
            "do_sample": True,
            "top_k": 0,
            "top_p": 0.90,
            "temperature": 1.0
        }
    },

    {
        "Strategy": "Temperature Sampling",
        "Parameters": "temperature=0.70, top_k=0, top_p=1.0",
        "Settings": {
            "do_sample": True,
            "top_k": 0,
            "top_p": 1.0,
            "temperature": 0.70
        }
    }
]

decoding_records = []

for strategy in decoding_strategies:

    with torch.no_grad():

        strategy_output_ids = gpt2_model.generate(
            **decoding_inputs,
            max_new_tokens=30,
            pad_token_id=gpt2_tokenizer.eos_token_id,
            **strategy["Settings"]
        )

    strategy_text = gpt2_tokenizer.decode(
        strategy_output_ids[0],
        skip_special_tokens=True
    )

    decoding_records.append({
        "Decoding Strategy": strategy["Strategy"],
        "Settings": strategy["Parameters"],
        "Generated Output": strategy_text
    })

decoding_df = pd.DataFrame(decoding_records)

print("\nDECODING STRATEGY COMPARISON")
print("=" * 80)

print("\nCommon Prompt:")
print(decoding_prompt)

display(decoding_df)

display(HTML("""
<div style="
    background:#eff6ff;
    border-left:5px solid #2563eb;
    padding:18px;
    border-radius:8px;
">

<b>Observation Guide:</b>

<ul>
    <li>Greedy decoding is deterministic and selects the highest probability token.</li>
    <li>Beam search evaluates multiple candidate sequences.</li>
    <li>Top-k sampling restricts selection to the k most likely tokens.</li>
    <li>Top-p sampling selects from a cumulative probability-based token set.</li>
    <li>Temperature changes the sharpness of the token probability distribution.</li>
</ul>

</div>
"""))


# ---------------------------------------------------------------------
# SECTION 8: 5.7 KV CACHE INFERENCE SPEED COMPARISON
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
5.7 Investigate KV Cache and Inference Speed
</h2>

<p>
During autoregressive generation, the model repeatedly processes
previous tokens. KV caching stores previously calculated Key and
Value representations so that they can be reused in later steps.
</p>

<p>
This experiment compares generation time with caching enabled
and disabled. Warm-up runs are performed before timing, and
multiple repetitions are used to reduce measurement variability.
</p>
"""))

cache_prompt = "Transformers are useful because they can"

cache_inputs = gpt2_tokenizer(
    cache_prompt,
    return_tensors="pt"
)

CACHE_GENERATION_TOKENS = 30
CACHE_REPETITIONS = 3

# Warm-up runs
with torch.no_grad():

    gpt2_model.generate(
        **cache_inputs,
        max_new_tokens=5,
        use_cache=True,
        pad_token_id=gpt2_tokenizer.eos_token_id
    )

    gpt2_model.generate(
        **cache_inputs,
        max_new_tokens=5,
        use_cache=False,
        pad_token_id=gpt2_tokenizer.eos_token_id
    )

cache_timing_records = []

for cache_setting in [True, False]:

    cache_setting_times = []

    for repetition in range(CACHE_REPETITIONS):

        start_time = time.perf_counter()

        with torch.no_grad():

            cache_generated_ids = gpt2_model.generate(
                **cache_inputs,
                max_new_tokens=CACHE_GENERATION_TOKENS,
                use_cache=cache_setting,
                do_sample=False,
                pad_token_id=gpt2_tokenizer.eos_token_id
            )

        end_time = time.perf_counter()

        elapsed_time = end_time - start_time

        cache_setting_times.append(elapsed_time)

    cache_timing_records.append({
        "KV Cache": "Enabled" if cache_setting else "Disabled",
        "use_cache": cache_setting,
        "Repetitions": CACHE_REPETITIONS,
        "Average Time (Seconds)": np.mean(cache_setting_times),
        "Minimum Time (Seconds)": np.min(cache_setting_times),
        "Maximum Time (Seconds)": np.max(cache_setting_times)
    })

cache_timing_df = pd.DataFrame(
    cache_timing_records
)

cache_timing_df[
    [
        "Average Time (Seconds)",
        "Minimum Time (Seconds)",
        "Maximum Time (Seconds)"
    ]
] = cache_timing_df[
    [
        "Average Time (Seconds)",
        "Minimum Time (Seconds)",
        "Maximum Time (Seconds)"
    ]
].round(4)

print("\nGPT-2 KV CACHE TIMING RESULTS")
print("=" * 80)

print("Prompt:", cache_prompt)
print("Generated Tokens:", CACHE_GENERATION_TOKENS)
print("Repetitions:", CACHE_REPETITIONS)

display(cache_timing_df)

cache_enabled_time = cache_timing_records[0]["Average Time (Seconds)"]

cache_disabled_time = cache_timing_records[1]["Average Time (Seconds)"]

if cache_enabled_time > 0:

    cache_speed_ratio = cache_disabled_time / cache_enabled_time

else:

    cache_speed_ratio = np.nan

print("\nKV CACHE ANALYSIS")
print("=" * 60)

print(f"Average Time With Cache    : {cache_enabled_time:.4f} seconds")
print(f"Average Time Without Cache : {cache_disabled_time:.4f} seconds")
print(f"Relative Timing Ratio      : {cache_speed_ratio:.2f}x")

if cache_speed_ratio > 1:

    print("In this measurement, KV caching reduced generation time.")

elif cache_speed_ratio < 1:

    print("In this measurement, KV caching did not reduce generation time.")

else:

    print("Both configurations showed similar generation times.")

plt.figure(figsize=(8, 5))

plt.bar(
    cache_timing_df["KV Cache"],
    cache_timing_df["Average Time (Seconds)"],
    color=["#2563eb", "#60a5fa"]
)

plt.title("GPT-2 Generation Time: KV Cache Enabled vs Disabled")
plt.xlabel("KV Cache Configuration")
plt.ylabel("Average Generation Time (Seconds)")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()

print("\nKV Cache Timing Experiment Completed.")

print(
    "\nNote: Timing depends on hardware, software, model loading, "
    "generation length and system load."
)


# ---------------------------------------------------------------------
# SECTION 9: 5.8 COMPARE DISTILBERT, GPT-2 AND T5-SMALL
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
5.8 Compare Encoder, Decoder-Only and Encoder-Decoder Models
</h2>

<p>
DistilBERT, GPT-2 and T5-Small represent different Transformer
architectures. Their attention mechanisms and training objectives
make them suitable for different NLP tasks.
</p>
"""))

model_comparison_df = pd.DataFrame({
    "Feature": [
        "Architecture",
        "Attention Type",
        "Information Access",
        "Main Objective",
        "Typical Tasks",
        "Strength",
        "Limitation"
    ],

    "DistilBERT": [
        "Encoder-Only",
        "Bidirectional Self-Attention",
        "Left and Right Context",
        "Masked Language Modelling / Distillation",
        "Classification, Embeddings, Fill-Mask",
        "Strong contextual text understanding",
        "Not designed for unrestricted autoregressive generation"
    ],

    "GPT-2": [
        "Decoder-Only",
        "Causal Self-Attention",
        "Previous and Current Tokens",
        "Autoregressive Language Modelling",
        "Text Generation, Completion",
        "Sequential text generation",
        "Cannot directly use a separate encoder's representations"
    ],

    "T5-Small": [
        "Encoder-Decoder",
        "Encoder Self-Attention, Decoder Masked Self-Attention and Cross-Attention",
        "Encoder Uses Input Context; Decoder Generates Sequentially",
        "Text-to-Text Learning",
        "Translation, Summarization, Text Transformation",
        "Uses input context to generate task outputs",
        "Generation requires encoder and decoder computation"
    ]
})

display(model_comparison_df)


# ---------------------------------------------------------------------
# SECTION 10: RESULTS, ANALYSIS & CONCLUSION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#0f172a,#1e3a8a);
    color:white;
    padding:30px;
    border-radius:15px;
    font-family:Arial,sans-serif;
">

    <h2 style="text-align:center;color:#bfdbfe;">
        TASK 5: RESULTS & ANALYSIS
    </h2>

    <hr style="border:1px solid #93c5fd;">

    <h3>Key Observations</h3>

    <ul>
        <li>
            Transformer decoder blocks use masked self-attention
            to process previously generated tokens.
        </li>

        <li>
            Cross-attention allows decoder queries to use encoder
            key and value representations.
        </li>

        <li>
            T5-Small performs translation using an encoder-decoder
            Transformer architecture.
        </li>

        <li>
            Cross-attention visualization shows how decoder
            positions attend to source input tokens.
        </li>

        <li>
            Manual greedy decoding selects the highest probability
            next token using Argmax at each generation step.
        </li>

        <li>
            Beam search and sampling methods produce different
            generation behavior and output sequences.
        </li>

        <li>
            KV caching reuses previously calculated key and value
            representations during autoregressive inference.
        </li>

        <li>
            DistilBERT, GPT-2 and T5-Small differ in architecture,
            attention behavior and supported NLP tasks.
        </li>
    </ul>

    <h3>Conclusion</h3>

    <p>
        This practical examined the Transformer decoder architecture
        and the role of cross-attention in encoder-decoder models.
        T5-Small was used for translation and cross-attention
        visualization. GPT-2 was used to demonstrate manual greedy
        decoding and compare different text generation strategies.
        Inference time was measured with and without KV caching.
        Finally, encoder-only, decoder-only and encoder-decoder
        Transformer architectures were compared to understand their
        attention mechanisms and practical applications.
    </p>

    <hr style="border:1px solid #93c5fd;">

    <h3>Learning Outcomes</h3>

    <ul>
        <li>Understood the complete Transformer decoder architecture.</li>
        <li>Distinguished self-attention from cross-attention.</li>
        <li>Performed translation using T5-Small.</li>
        <li>Extracted and visualized cross-attention weights.</li>
        <li>Implemented manual greedy decoding using GPT-2.</li>
        <li>Compared multiple autoregressive decoding strategies.</li>
        <li>Measured inference performance with and without KV caching.</li>
        <li>Compared encoder-only, decoder-only and encoder-decoder models.</li>
    </ul>

    <p style="text-align:center;font-size:18px;">
        <b>TASK 5 COMPLETED SUCCESSFULLY</b>
    </p>

    <p style="text-align:center;">
        Deep Learning Practical 6 | Transformer Decoder & Cross-Attention
    </p>

</div>
"""))

print("\n" + "=" * 75)
print("TASK 5: TRANSFORMER DECODER & CROSS-ATTENTION")
print("ALL SECTIONS EXECUTED SUCCESSFULLY")
print("=" * 75)


# In[27]:


# =====================================================================
# DEEP LEARNING PRACTICAL 6
# TASK 6: MINI APPLICATION, MODEL EVALUATION & LIMITATIONS
# IMDB Sentiment Evaluation | Truncation | Inference Cost
# Hallucination Analysis | Mini Text Toolkit | Reflection
# =====================================================================


# ---------------------------------------------------------------------
# SECTION 1: PROFESSIONAL TASK INTRODUCTION
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#0f172a,#1e3a8a,#2563eb);
    color:white;
    padding:35px;
    border-radius:18px;
    font-family:Arial,sans-serif;
    margin-bottom:25px;
">

    <h1 style="text-align:center;font-size:32px;">
        TASK 6: MINI APPLICATION & MODEL EVALUATION
    </h1>

    <h3 style="text-align:center;color:#bfdbfe;">
        Sentiment Analysis • Truncation • Inference Cost • Hallucination
    </h3>

    <hr style="border:1px solid #93c5fd;">

    <h3>Objective</h3>

    <p>
        Evaluate a pretrained sentiment classification model on IMDB
        movie reviews, investigate the effect of sequence truncation,
        measure inference cost, examine factual text generation,
        and develop a mini text-processing application using pretrained
        Transformer models.
    </p>

    <h3>Practical Activities</h3>

    <ul>
        <li>Evaluate sentiment classification on 200 IMDB reviews.</li>
        <li>Calculate Accuracy, Precision, Recall and F1-score.</li>
        <li>Visualize the Confusion Matrix.</li>
        <li>Compare sequence truncation lengths of 64, 128, 256 and 512.</li>
        <li>Measure inference time at different sequence lengths.</li>
        <li>Investigate factual generation and possible hallucinations.</li>
        <li>Build a mini text toolkit using pretrained models.</li>
        <li>Document limitations, learning outcomes and conclusions.</li>
    </ul>

    <hr style="border:1px solid #93c5fd;">

    <p style="text-align:center;">
        <b>Deep Learning Practical 6 | Task 6</b>
    </p>

</div>
"""))


# ---------------------------------------------------------------------
# SECTION 2: CONFIGURATION & PRETRAINED MODELS
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.0 Configuration and Pretrained Models
</h2>

<p>
This practical uses pretrained Transformer models without additional
training or fine-tuning. The sentiment model predicts whether a movie
review expresses positive or negative sentiment.
</p>

<p>
A pretrained T5 model is used for text summarization,
while GPT-2 is used to investigate factual text generation.
</p>
"""))


# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
set_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Pretrained model identifiers
SENTIMENT_MODEL_ID = (
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

SUMMARIZATION_MODEL_ID = "google-t5/t5-small"

GENERATION_MODEL_ID = "openai-community/gpt2"


print("=" * 75)
print("TASK 6 MODEL CONFIGURATION")
print("=" * 75)

print("Sentiment Model:", SENTIMENT_MODEL_ID)
print("Summarization Model:", SUMMARIZATION_MODEL_ID)
print("Generation Model:", GENERATION_MODEL_ID)
print("Execution Device:", DEVICE)

print("=" * 75)


# ---------------------------------------------------------------------
# LOAD PRETRAINED SENTIMENT MODEL
# ---------------------------------------------------------------------

sentiment_tokenizer = AutoTokenizer.from_pretrained(
    SENTIMENT_MODEL_ID
)

sentiment_model = AutoModelForSequenceClassification.from_pretrained(
    SENTIMENT_MODEL_ID
)

sentiment_model.to(DEVICE)
sentiment_model.eval()

print("\nPretrained sentiment model loaded successfully.")


# ---------------------------------------------------------------------
# SECTION 3: 6.1 LOAD IMDB DATASET WITHOUT load_dataset()
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.1 Evaluate Pretrained Sentiment Model on 200 IMDB Reviews
</h2>

<p>
The IMDB dataset contains movie reviews labeled as positive or negative.
A pretrained DistilBERT sentiment classifier is evaluated on 200 reviews
from the test split without additional training or fine-tuning.
</p>

<p>
The dataset is downloaded directly and loaded locally to avoid
Hugging Face dataset URI compatibility issues.
</p>
"""))


# Dataset Configuration
DATA_DIR = Path("imdb_data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

IMDB_URL = (
    "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
)

IMDB_ARCHIVE = DATA_DIR / "aclImdb_v1.tar.gz"
IMDB_EXTRACTED = DATA_DIR / "aclImdb"

# Required folders
TEST_NEG = IMDB_EXTRACTED / "test" / "neg"
TEST_POS = IMDB_EXTRACTED / "test" / "pos"

print("=" * 75)
print("IMDB DATASET PREPARATION")
print("=" * 75)

# Check whether dataset extraction is complete
dataset_ready = (
    TEST_NEG.exists()
    and TEST_POS.exists()
    and len(list(TEST_NEG.glob("*.txt"))) > 0
    and len(list(TEST_POS.glob("*.txt"))) > 0
)

# Download only if archive is missing
if not IMDB_ARCHIVE.exists():

    print("\nDownloading IMDB dataset...")
    print("Dataset size is approximately 84 MB.")

    urllib.request.urlretrieve(
        IMDB_URL,
        IMDB_ARCHIVE
    )

    print("Download completed successfully!")

else:
    print("\nDataset archive already exists.")
    print("Skipping download.")

# Extract if folders are missing or incomplete
if not dataset_ready:

    print("\nExtracting IMDB dataset...")
    print("This may take several minutes.")

    with tarfile.open(IMDB_ARCHIVE, "r:gz") as tar:

        members = tar.getmembers()

        print(f"Total archive entries: {len(members)}")

        for member in tqdm(
            members,
            desc="Extracting IMDB files",
            unit="file"
        ):

            tar.extract(
                member,
                path=DATA_DIR,
                filter="data"
            )

    print("\nExtraction completed successfully!")

else:
    print("\nIMDB dataset is already extracted.")
    print("Skipping extraction.")

# Verify dataset folders after extraction
if not TEST_NEG.exists() or not TEST_POS.exists():

    raise FileNotFoundError(
        "IMDB test folders were not found. "
        "Please check the extraction path."
    )

# Read Positive and Negative Test Reviews
review_texts = []
true_labels = []

print("\nLoading negative reviews...")

negative_files = sorted(
    TEST_NEG.glob("*.txt")
)

for review_file in tqdm(
    negative_files,
    desc="Negative Reviews",
    unit="review"
):

    with open(
        review_file,
        "r",
        encoding="utf-8"
    ) as file:

        review_text = file.read()

    review_texts.append(review_text)
    true_labels.append(0)

print("\nLoading positive reviews...")

positive_files = sorted(
    TEST_POS.glob("*.txt")
)

for review_file in tqdm(
    positive_files,
    desc="Positive Reviews",
    unit="review"
):

    with open(
        review_file,
        "r",
        encoding="utf-8"
    ) as file:

        review_text = file.read()

    review_texts.append(review_text)
    true_labels.append(1)

# Convert to NumPy arrays
review_texts = np.array(
    review_texts,
    dtype=object
)

true_labels = np.array(
    true_labels
)

# Validate dataset size
if len(review_texts) < 200:

    raise ValueError(
        f"Only {len(review_texts)} reviews were loaded. "
        "At least 200 are required."
    )

# Reproducible random selection of 200 reviews
rng = np.random.default_rng(SEED)

selected_indices = rng.choice(
    len(review_texts),
    size=200,
    replace=False
)

review_texts = review_texts[selected_indices]
true_labels = true_labels[selected_indices]

# Final Dataset Information
print("\n" + "=" * 75)
print("IMDB DATASET LOADED SUCCESSFULLY")
print("=" * 75)

print("Total reviews loaded:", len(review_texts))
print("Negative Reviews:", np.sum(true_labels == 0))
print("Positive Reviews:", np.sum(true_labels == 1))
print("Evaluation Sample Size:", len(review_texts))

print("=" * 75)

# ---------------------------------------------------------------------
# SECTION 4: 6.1 SENTIMENT EVALUATION FUNCTION & BASELINE EVALUATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.1.1 Sentiment Evaluation Function
</h2>
<p>
A reusable function performs batched inference with the pretrained
sentiment classifier and calculates Accuracy, Precision, Recall and F1.
No model training or fine-tuning is performed.
</p>
"""))


def evaluate_sentiment(
    texts,
    labels,
    max_length=512,
    batch_size=16
):
    """Evaluate a pretrained sentiment model on labeled text reviews."""

    all_predictions = []
    start_time = time.perf_counter()

    for batch_start in tqdm(
        range(0, len(texts), batch_size),
        desc=f"Sentiment inference (max_length={max_length})",
        unit="batch"
    ):
        batch_texts = list(texts[batch_start:batch_start + batch_size])

        encoded = sentiment_tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(DEVICE)
            for key, value in encoded.items()
        }

        with torch.inference_mode():
            outputs = sentiment_model(**encoded)
            batch_predictions = torch.argmax(outputs.logits, dim=-1)

        all_predictions.extend(
            batch_predictions.detach().cpu().numpy().tolist()
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time
    predictions = np.asarray(all_predictions)
    labels = np.asarray(labels)

    metrics = {
        "Accuracy": accuracy_score(labels, predictions),
        "Precision": precision_score(labels, predictions, zero_division=0),
        "Recall": recall_score(labels, predictions, zero_division=0),
        "F1-Score": f1_score(labels, predictions, zero_division=0),
        "Inference Time (s)": elapsed_time
    }

    return predictions, metrics


# Baseline evaluation on the selected 200 IMDB test reviews
baseline_predictions, baseline_metrics = evaluate_sentiment(
    review_texts,
    true_labels,
    max_length=512,
    batch_size=16
)

baseline_df = pd.DataFrame(
    list(baseline_metrics.items()),
    columns=["Evaluation Metric", "Score"]
)

display(HTML("""
<h3 style="color:#1e40af;">Baseline Model Evaluation — 200 IMDB Reviews</h3>
"""))

display(
    baseline_df.style.format({"Score": "{:.4f}"}).hide(axis="index")
)

print("\\nClassification Report:")
print(
    classification_report(
        true_labels,
        baseline_predictions,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

# Confusion Matrix
cm = confusion_matrix(
    true_labels,
    baseline_predictions,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)
plt.title("Confusion Matrix — Pretrained Sentiment Model")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------
# SECTION 5: 6.2 EFFECT OF TRUNCATION LENGTH
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.2 Effect of Truncation Length
</h2>

<p>
Transformer models process a limited number of tokens in each input.
When a review exceeds the configured maximum sequence length,
the tokenizer truncates the remaining tokens.
</p>

<p>
This experiment evaluates the same 200 reviews using maximum sequence
lengths of 64, 128, 256 and 512 tokens. Accuracy and inference time
are recorded for each configuration.
</p>
"""))


MAX_LENGTHS = [64, 128, 256, 512]

truncation_results = []

for max_len in MAX_LENGTHS:

    predictions, metrics = evaluate_sentiment(
        review_texts,
        true_labels,
        max_length=max_len,
        batch_size=16
    )

    truncation_results.append({

        "Maximum Length": max_len,
        "Accuracy": metrics["Accuracy"],
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
        "F1-Score": metrics["F1-Score"],
        "Inference Time (s)": metrics["Inference Time (s)"]
    })


truncation_df = pd.DataFrame(
    truncation_results
)

display(
    truncation_df.style.format({

        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-Score": "{:.4f}",
        "Inference Time (s)": "{:.4f}"

    }).hide(axis="index")
)


# ---------------------------------------------------------------------
# COUNT REVIEWS AFFECTED BY TRUNCATION
# ---------------------------------------------------------------------

review_token_lengths = [

    len(
        sentiment_tokenizer(
            review,
            truncation=False
        )["input_ids"]
    )

    for review in review_texts
]


truncation_counts = []

for max_len in MAX_LENGTHS:

    affected_reviews = sum(
        token_length > max_len
        for token_length in review_token_lengths
    )

    truncation_counts.append({

        "Maximum Length": max_len,
        "Reviews Exceeding Limit": affected_reviews,
        "Total Reviews": len(review_texts),

        "Affected Percentage": (
            affected_reviews / len(review_texts)
        ) * 100
    })


truncation_count_df = pd.DataFrame(
    truncation_counts
)

display(HTML("""
<h3 style="color:#1e40af;">
Reviews Affected by Truncation
</h3>
"""))

display(
    truncation_count_df.style.format({
        "Affected Percentage": "{:.2f}%"
    }).hide(axis="index")
)


# ---------------------------------------------------------------------
# ACCURACY COMPARISON CHART
# ---------------------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    truncation_df["Maximum Length"],
    truncation_df["Accuracy"],
    marker="o",
    linewidth=2
)

plt.title(
    "Sentiment Accuracy vs Maximum Sequence Length"
)

plt.xlabel("Maximum Sequence Length")
plt.ylabel("Accuracy")

plt.xticks(MAX_LENGTHS)
plt.grid(True)

plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------
# INFERENCE TIME CHART
# ---------------------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    truncation_df["Maximum Length"],
    truncation_df["Inference Time (s)"],
    marker="o",
    linewidth=2
)

plt.title(
    "Inference Time vs Maximum Sequence Length"
)

plt.xlabel("Maximum Sequence Length")
plt.ylabel("Inference Time (Seconds)")

plt.xticks(MAX_LENGTHS)
plt.grid(True)

plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------
# SECTION 6: 6.3 COST GROWS WITH SEQUENCE LENGTH
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.3 Cost Grows with Sequence Length
</h2>

<p>
Self-attention calculates interactions between tokens in a sequence.
Its attention computation grows approximately quadratically with
sequence length.
</p>

<p>
This benchmark measures the forward-pass time of the pretrained
sentiment model at different sequence lengths. Warm-up runs are
performed before timing, and multiple measurements are averaged.
</p>
"""))


BENCHMARK_LENGTHS = [64, 128, 256, 512]

benchmark_batch_size = 4
warmup_runs = 2
measurement_runs = 5

benchmark_results = []

for seq_length in BENCHMARK_LENGTHS:

    dummy_input = torch.randint(
        low=0,
        high=sentiment_tokenizer.vocab_size,
        size=(benchmark_batch_size, seq_length),
        dtype=torch.long
    ).to(DEVICE)

    dummy_mask = torch.ones_like(
        dummy_input
    )

    # Warm-up
    for _ in range(warmup_runs):

        with torch.inference_mode():

            _ = sentiment_model(
                input_ids=dummy_input,
                attention_mask=dummy_mask
            )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    timings = []

    # Repeated measurements
    for _ in range(measurement_runs):

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        with torch.inference_mode():

            _ = sentiment_model(
                input_ids=dummy_input,
                attention_mask=dummy_mask
            )

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time

        timings.append(elapsed)

    average_time = np.mean(timings)

    benchmark_results.append({

        "Sequence Length": seq_length,
        "Batch Size": benchmark_batch_size,
        "Average Forward Time (s)": average_time,
        "Tokens per Batch": (
            seq_length * benchmark_batch_size
        )
    })


benchmark_df = pd.DataFrame(
    benchmark_results
)

display(
    benchmark_df.style.format({
        "Average Forward Time (s)": "{:.6f}"
    }).hide(axis="index")
)


# ---------------------------------------------------------------------
# FORWARD-PASS COST PLOT
# ---------------------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    benchmark_df["Sequence Length"],
    benchmark_df["Average Forward Time (s)"],
    marker="o",
    linewidth=2
)

plt.title(
    "Transformer Forward-Pass Cost vs Sequence Length"
)

plt.xlabel("Sequence Length")
plt.ylabel("Average Forward Time (Seconds)")

plt.xticks(BENCHMARK_LENGTHS)
plt.grid(True)

plt.tight_layout()
plt.show()



# ---------------------------------------------------------------------
# SECTION 7: 6.4 HALLUCINATION CHECK
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.4 Hallucination Check
</h2>

<p>
A language model may produce fluent and confident text that contains
incorrect or unsupported information. This behavior is commonly
described as hallucination.
</p>

<p>
GPT-2 is used to generate a short continuation for factual prompts.
The generated text is reviewed against reliable reference information.
The model's output is not treated as verified fact.
</p>
"""))


# ---------------------------------------------------------------------
# LOAD GPT-2 PRETRAINED GENERATION MODEL
# ---------------------------------------------------------------------

generation_tokenizer = AutoTokenizer.from_pretrained(
    GENERATION_MODEL_ID
)

generation_model = AutoModelForCausalLM.from_pretrained(
    GENERATION_MODEL_ID
)

generation_model.to(DEVICE)
generation_model.eval()


# GPT-2 has no separate padding token by default
generation_tokenizer.pad_token = (
    generation_tokenizer.eos_token
)

generation_model.config.pad_token_id = (
    generation_model.config.eos_token_id
)


# ---------------------------------------------------------------------
# FACTUAL PROMPTS
# ---------------------------------------------------------------------

factual_prompts = [

    "The capital city of France is",
    "The Earth revolves around",
    "Water freezes at",
    "The largest planet in our solar system is",
    "The human body has approximately"

]


# ---------------------------------------------------------------------
# GENERATE 30 TOKENS FOR EACH PROMPT
# ---------------------------------------------------------------------

hallucination_results = []

for prompt in factual_prompts:

    encoded_prompt = generation_tokenizer(
        prompt,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():

        generated_ids = generation_model.generate(
            **encoded_prompt,
            max_new_tokens=30,
            do_sample=False,
            pad_token_id=generation_tokenizer.eos_token_id
        )

    generated_text = generation_tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    hallucination_results.append({

        "Prompt": prompt,
        "Generated Output": generated_text

    })


# ---------------------------------------------------------------------
# MANUAL FACTUAL EVALUATION
# ---------------------------------------------------------------------

factual_evaluations = [

    {
        "Human Evaluation": "Incorrect",
        "Evaluation Notes": (
            "The generated text does not correctly answer the prompt. "
            "The capital of France is Paris."
        )
    },

    {
        "Human Evaluation": "Partially Correct",
        "Evaluation Notes": (
            "The Earth revolves around the Sun, but the Sun is not "
            "the center of the universe."
        )
    },

    {
        "Human Evaluation": "Incorrect",
        "Evaluation Notes": (
            "Water freezes at approximately 0 degrees Celsius "
            "under standard atmospheric pressure."
        )
    },

    {
        "Human Evaluation": "Incorrect",
        "Evaluation Notes": (
            "Jupiter is the largest planet in our solar system. "
            "The generated output contains an incorrect factual claim."
        )
    },

    {
        "Human Evaluation": "Incorrect",
        "Evaluation Notes": (
            "The human body contains trillions of cells, not "
            "approximately 1.5 billion."
        )
    }

]


# Attach human evaluation to each generated output
for i in range(len(hallucination_results)):

    hallucination_results[i]["Human Evaluation"] = (
        factual_evaluations[i]["Human Evaluation"]
    )

    hallucination_results[i]["Evaluation Notes"] = (
        factual_evaluations[i]["Evaluation Notes"]
    )


# ---------------------------------------------------------------------
# CREATE FINAL EVALUATION TABLE
# ---------------------------------------------------------------------

hallucination_df = pd.DataFrame(
    hallucination_results
)

display(
    hallucination_df.style.hide(axis="index")
)


# ---------------------------------------------------------------------
# HALLUCINATION EVALUATION SUMMARY
# ---------------------------------------------------------------------

evaluation_counts = hallucination_df[
    "Human Evaluation"
].value_counts()


display(HTML("""
<h3 style="color:#1d4ed8;">
Hallucination Evaluation Summary
</h3>
"""))

display(evaluation_counts)


total_prompts = len(hallucination_df)

incorrect_count = (
    hallucination_df["Human Evaluation"] == "Incorrect"
).sum()

partially_correct_count = (
    hallucination_df["Human Evaluation"] == "Partially Correct"
).sum()

correct_count = (
    hallucination_df["Human Evaluation"] == "Correct"
).sum()


incorrect_percentage = (
    incorrect_count / total_prompts
) * 100


print("Total factual prompts:", total_prompts)
print("Correct outputs:", correct_count)
print("Partially correct outputs:", partially_correct_count)
print("Incorrect outputs:", incorrect_count)

print(
    "Incorrect output percentage:",
    round(incorrect_percentage, 2),
    "%"
)


# ---------------------------------------------------------------------
# FINAL HALLUCINATION ANALYSIS
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:#fff7ed;
    border-left:5px solid #ea580c;
    padding:18px;
    border-radius:8px;
    font-family:Arial,sans-serif;
">

    <h3 style="color:#9a3412;">
        Hallucination Analysis
    </h3>

    <p>
        The generated outputs were manually reviewed against factual
        reference information. The evaluation shows that GPT-2 may
        generate incorrect or partially correct factual statements.
    </p>

    <p>
        The model sometimes produces fluent text without providing
        an accurate answer. This demonstrates that language generation
        does not guarantee factual correctness.
    </p>

    <p>
        Manual evaluation is important because generated text must
        be checked for factual accuracy before it can be trusted.
    </p>

    <p>
        <b>Conclusion:</b> GPT-2 is useful for text generation, but it
        has limitations in factual reliability and may produce
        hallucinated information.
    </p>

</div>
"""))


# ---------------------------------------------------------------------
# SECTION 8: 6.5 BUILD THE MINI TEXT TOOLKIT
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.5 Build the Mini Text Toolkit
</h2>

<p>
The mini text toolkit combines pretrained sentiment analysis,
text summarization and tokenizer inspection into one reusable function.
</p>

<h3>Toolkit Features</h3>

<ul>
    <li>Sentiment label and confidence score.</li>
    <li>Short text summary.</li>
    <li>Token count.</li>
    <li>Truncation status.</li>
    <li>Handling for empty input.</li>
    <li>Handling for long input.</li>
</ul>
"""))


# Load pretrained T5 summarization model
summary_tokenizer = AutoTokenizer.from_pretrained(
    SUMMARIZATION_MODEL_ID
)

summary_model = AutoModelForSeq2SeqLM.from_pretrained(
    SUMMARIZATION_MODEL_ID
)

summary_model.to(DEVICE)
summary_model.eval()

print("Pretrained summarization model loaded successfully.")


# ---------------------------------------------------------------------
# MINI APPLICATION FUNCTION
# ---------------------------------------------------------------------

def text_toolkit(
    text,
    sentiment_max_length=512,
    summary_max_input_length=512,
    summary_max_output_length=60
):

    # Handle empty input
    if not isinstance(text, str) or not text.strip():

        return {

            "Sentiment": "Not Available",
            "Sentiment Score": 0.0,
            "Summary": "Please provide non-empty text.",
            "Token Count": 0,
            "Truncated": False,
            "Status": "Empty Input"
        }

    # Token count before truncation
    original_tokens = sentiment_tokenizer(
        text,
        truncation=False
    )["input_ids"]

    token_count = len(original_tokens)

    truncated = (
        token_count > sentiment_max_length
    )

    # Sentiment analysis
    sentiment_inputs = sentiment_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=sentiment_max_length
    ).to(DEVICE)

    with torch.inference_mode():

        sentiment_outputs = sentiment_model(
            **sentiment_inputs
        )

        sentiment_probabilities = torch.softmax(
            sentiment_outputs.logits,
            dim=-1
        )[0]

        sentiment_id = torch.argmax(
            sentiment_probabilities
        ).item()

        sentiment_score = sentiment_probabilities[
            sentiment_id
        ].item()

    sentiment_label = (
        sentiment_model.config.id2label[
            sentiment_id
        ]
    )

    # Text summarization
    summary_input_text = (
        "summarize: " + text
    )

    summary_inputs = summary_tokenizer(
        summary_input_text,
        return_tensors="pt",
        truncation=True,
        max_length=summary_max_input_length
    ).to(DEVICE)

    with torch.inference_mode():

        summary_outputs = summary_model.generate(
            **summary_inputs,
            max_new_tokens=summary_max_output_length,
            num_beams=4,
            early_stopping=True
        )

    summary_text = summary_tokenizer.decode(
        summary_outputs[0],
        skip_special_tokens=True
    )

    return {

        "Sentiment": sentiment_label,

        "Sentiment Score": round(
            sentiment_score,
            4
        ),

        "Summary": summary_text,
        "Token Count": token_count,
        "Truncated": truncated,
        "Status": "Processed Successfully"
    }


# ---------------------------------------------------------------------
# SECTION 9: MINI TOOLKIT APPLICATION DEMONSTRATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.5.1 Mini Toolkit Demonstration
</h2>

<p>
The toolkit is tested on different types of input text to verify
sentiment prediction, summarization, token counting and truncation
handling.
</p>
"""))


demo_texts = [

    """
    This movie was absolutely fantastic. The actors delivered
    outstanding performances, the screenplay was intelligent,
    and the direction was brilliant. I enjoyed every minute
    of the film and would definitely recommend it.
    """,

    """
    The film was disappointing. The story was predictable,
    the acting felt weak, and the movie was unnecessarily long.
    I would not recommend watching it.
    """,

    """
    Artificial intelligence is a field of computer science
    that focuses on developing systems capable of performing
    tasks that normally require human intelligence.
    """,

    ""
]


toolkit_results = []

for index, demo_text in enumerate(
    demo_texts,
    start=1
):

    result = text_toolkit(
        demo_text
    )

    toolkit_results.append({

        "Example": index,

        "Input Text": (
            demo_text.strip()
            if demo_text.strip()
            else "[EMPTY INPUT]"
        ),

        "Sentiment": result["Sentiment"],
        "Sentiment Score": result["Sentiment Score"],
        "Summary": result["Summary"],
        "Token Count": result["Token Count"],
        "Truncated": result["Truncated"],
        "Status": result["Status"]
    })


toolkit_df = pd.DataFrame(
    toolkit_results
)

display(
    toolkit_df.style.hide(axis="index")
)


# ---------------------------------------------------------------------
# SECTION 10: LONG INPUT HANDLING
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.5.2 Long Input Handling
</h2>

<p>
The toolkit is tested with a long input to verify that the tokenizer
detects whether the sentiment model's maximum sequence length
is exceeded.
</p>
"""))


long_text = (

    "This is a long text used to test Transformer truncation behavior. "
    "The input contains repeated sentences so that the token count "
    "exceeds the model's maximum sequence length. "

) * 150


long_input_result = text_toolkit(
    long_text,
    sentiment_max_length=128,
    summary_max_input_length=512
)


long_input_df = pd.DataFrame(
    list(long_input_result.items()),
    columns=["Toolkit Output", "Value"]
)

display(
    long_input_df.style.hide(axis="index")
)


# ---------------------------------------------------------------------
# SECTION 11: 6.6 REFLECTION — MARKDOWN
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.6 Reflection
</h2>

<div style="
    background:#eff6ff;
    border:1px solid #bfdbfe;
    padding:22px;
    border-radius:12px;
    font-family:Arial,sans-serif;
">

    <h3 style="color:#1e40af;">
        What I Understood
    </h3>

    <p>
        This practical demonstrated how pretrained Transformer models
        can be used for sentiment classification, text summarization
        and text generation without training a new model from scratch.
        Evaluation metrics provide a quantitative way to measure
        classification performance.
    </p>

    <h3 style="color:#1e40af;">
        What Remains Unclear
    </h3>

    <p>
        The internal reasoning of large language models, the causes
        of hallucinations, and the relationship between model size,
        context length and factual reliability require further study.
    </p>

    <h3 style="color:#1e40af;">
        One Real-World Model Disadvantage
    </h3>

    <p>
        Transformer models have computational costs that increase
        with sequence length. Long inputs require more memory and
        inference time. Truncation may also remove important context
        from a review or document.
    </p>

    <h3 style="color:#1e40af;">
        Suitable Model Family or Use Case
    </h3>

    <p>
        Smaller pretrained models such as DistilBERT can be suitable
        for sentiment classification when lower latency and reduced
        computational requirements are important. Encoder-decoder
        models such as T5 can be useful for text summarization and
        other text-to-text applications.
    </p>

</div>
"""))


# ---------------------------------------------------------------------
# SECTION 12: 6.7 NOTEBOOK QUALITY & ENVIRONMENT VERIFICATION
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
6.7 Notebook Quality and Environment Verification
</h2>

<p>
The notebook environment is inspected to document library versions,
execution device and reproducibility settings.
</p>

<p>
Before submission, the complete notebook should be restarted
and executed from top to bottom to confirm that all cells,
outputs and plots are reproducible.
</p>
"""))


environment_details = {

    "Python Version": platform.python_version(),

    "PyTorch Version": torch.__version__,

    "Transformers Version": __import__(
        "transformers"
    ).__version__,

    "Datasets Version": __import__(
        "datasets"
    ).__version__,

    "Hugging Face Hub Version": __import__(
        "huggingface_hub"
    ).__version__,

    "NumPy Version": np.__version__,

    "Pandas Version": pd.__version__,

    "Scikit-learn Version": __import__(
        "sklearn"
    ).__version__,

    "Device": str(DEVICE),

    "Random Seed": SEED,

    "Sentiment Model": SENTIMENT_MODEL_ID,

    "Summarization Model": SUMMARIZATION_MODEL_ID,

    "Generation Model": GENERATION_MODEL_ID
}


environment_df = pd.DataFrame(
    list(environment_details.items()),
    columns=["Environment Property", "Value"]
)

display(
    environment_df.style.hide(axis="index")
)


# ---------------------------------------------------------------------
# SECTION 13: RESULTS & ANALYSIS
# ---------------------------------------------------------------------

display(HTML("""
<h2 style="color:#1d4ed8;border-bottom:3px solid #93c5fd;padding-bottom:8px;">
Results & Analysis
</h2>

<p>
The pretrained sentiment model was evaluated on 200 IMDB reviews.
Accuracy, precision, recall, F1-score and a confusion matrix were
generated to examine classification performance.
</p>

<p>
The truncation experiment compared four maximum sequence lengths.
The resulting metrics and inference times demonstrate how input
length can influence model behavior and computational cost.
</p>

<p>
The forward-pass benchmark measured inference time at multiple
sequence lengths. Results depend on hardware, library versions,
model implementation and runtime conditions.
</p>

<p>
The factual generation experiment produced short continuations
from GPT-2. These outputs must be checked against reliable sources
before assigning correctness labels.
</p>

<p>
The mini text toolkit combined pretrained sentiment analysis,
summarization and token inspection into a reusable function.
It was tested with positive, negative, informational, empty and
long text inputs.
</p>
"""))


# ---------------------------------------------------------------------
# SECTION 14: TASK 6 CONCLUSION & LEARNING OUTCOMES
# ---------------------------------------------------------------------

display(HTML("""
<div style="
    background:linear-gradient(135deg,#064e3b,#047857);
    color:white;
    padding:28px;
    border-radius:15px;
    font-family:Arial,sans-serif;
    margin-top:25px;
">

    <h2 style="text-align:center;">
        TASK 6 COMPLETED SUCCESSFULLY
    </h2>

    <hr style="border:1px solid #6ee7b7;">

    <h3>Conclusion</h3>

    <p>
        This practical evaluated a pretrained Transformer sentiment
        classifier using 200 IMDB reviews. Classification metrics
        and a confusion matrix were generated to examine model
        performance.
    </p>

    <p>
        The effect of truncation was investigated using different
        maximum sequence lengths. Inference time was measured to
        examine computational cost as input length increased.
    </p>

    <p>
        Factual text generation was explored using GPT-2, highlighting
        the importance of checking generated information against
        reliable references. A mini text toolkit was developed to
        combine sentiment analysis, summarization, token counting
        and truncation detection.
    </p>

    <h3>Learning Outcomes</h3>

    <ul>
        <li>Evaluated a pretrained sentiment classification model.</li>
        <li>Calculated Accuracy, Precision, Recall and F1-score.</li>
        <li>Visualized classification performance using a Confusion Matrix.</li>
        <li>Investigated the effect of sequence truncation.</li>
        <li>Measured Transformer inference cost at different input lengths.</li>
        <li>Explored factual generation and hallucination risks.</li>
        <li>Developed a reusable mini text toolkit.</li>
        <li>Identified practical limitations of pretrained Transformer models.</li>
    </ul>

    <p style="text-align:center;color:#d1fae5;">
        Deep Learning Practical 6 | Task 6
    </p>

</div>
"""))


print("\n" + "=" * 75)
print("DEEP LEARNING PRACTICAL 6")
print("TASK 6: MINI APPLICATION & MODEL EVALUATION")
print("ALL SECTIONS EXECUTED SUCCESSFULLY")
print("=" * 75)


# In[ ]:




