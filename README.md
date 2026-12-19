# Support Ticket Router

An end-to-end multi-class text classification system that routes English customer support tickets to the right department (`queue`) using a fine-tuned **DistilBERT** model served via **FastAPI** and **Docker**.

---

## Overview

Support teams receive thousands of incoming tickets across departments such as `Technical Support`, `Billing and Payments`, `IT Support`, `Product Support`, and `Sales and Pre-Sales`. This project builds a clean, reproducible ML pipeline that:

- Prevents **data leakage** by removing post-ticket fields (`answer`) and internal metadata before splitting.
- Prevents **training-serving skew** by sharing a single pure-Python text formatter (`src/data/text.py`) between offline training and online serving.
- Tracks **experiment progression** from a simple Embedding + Mean Pooling baseline (`~0.408` val Macro F1) → BiLSTM (`~0.595` val Macro F1 with overfitting) → fine-tuned **DistilBERT** (`0.508` val / `0.491` test Macro F1 with strong generalization).
- Packages the inference API with **FastAPI**, **Docker** (CPU-only PyTorch, no `pandas` in serving), **pytest**, and **GitHub Actions CI**.

---

## Architecture

The offline training pipeline and online serving pipeline are decoupled, connected only by `src/data/text.py` and the `artifacts/` bundle:

```text
[Offline Training Pipeline]
Raw CSV -> src/data/clean.py & text.py -> Stratified Split (80/10/10)
        -> src/data/dataset.py -> scripts/train.py -> scripts/evaluate.py
                                                            |
                                                            v
                                      artifacts/ (model.pt, tokenizer/, label_map.json)
                                                            |
[Online Serving Pipeline]                                   v
Customer Request -> FastAPI (serving/app.py) -> text.py -> predictor.py -> {queue, confidence}
```

---

## Dataset & Preprocessing

- **Dataset:** [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`, `CC BY-NC 4.0`).
- **Target (`queue`):** 10 support departments.
- **Input (`text`):** Merged `subject` + `body` (subject placed first so truncation preserves the title).

### Preprocessing Steps

1. Filter to English rows only (`language == "en"`) and drop `language`.
2. Drop leakage and unused columns defined in `configs/config.yaml`: `type`, `priority`, `answer`, `version`, `tag_1` to `tag_8`.
3. Format `subject` and `body` using pure-Python `format_ticket_text()` (handles `None`/`NaN`, strips whitespace).
4. Drop rows with missing `queue`, empty `text`, and duplicate `text` **before** splitting.
5. Perform a stratified **80 / 10 / 10** train/val/test split (`seed: 42`).
6. Build `label_map.json` from the **train split only**.

---

## Model & Training

The classifier uses `DistilBertForSequenceClassification` initialized from **`distilbert-base-uncased`** in PyTorch and Hugging Face Transformers.

### Backbone Specifications (`distilbert-base-uncased`)

| Property | Value |
| :--- | :--- |
| Architecture | DistilBERT (6 layers, 12 heads, hidden size 768) |
| Tokenizer | `AutoTokenizer` (`distilbert-base-uncased`) |
| Max Sequence Length | `256` |
| Number of Classes | `10` |
| Padding | Dynamic per-batch padding via `make_collate_fn` |

### Training Configuration & Command

All core settings are centralized in `configs/config.yaml`:

- `batch_size`: `16`
- `learning_rate`: `2e-5` (AdamW, `weight_decay: 0.01`)
- `epochs`: `4`
- `max_len`: `256`
- `seed`: `42`

```bash
# 1. Prepare clean splits
python -m scripts.prepare_data

# 2. Train (saves best checkpoint by val Macro F1 to artifacts/)
python -m scripts.train

# 3. Evaluate on held-out test split (writes artifacts/metrics.json)
python -m scripts.evaluate
```

### Evaluation Metrics Table

Evaluated on the held-out test set (`1,634` tickets):

| Metric | Value |
| :--- | :---: |
| **Test Loss** | `1.326` |
| **Test Macro F1** | **`0.491`** |
| **Test Accuracy** | `0.556` |
| **Weighted F1** | `0.544` |
| **Val Macro F1 (Epoch 4)** | `0.508` |

Per-class highlights from `artifacts/metrics.json`:

| Department (`queue`) | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Billing and Payments | 0.78 | 0.78 | **0.78** | 160 |
| Service Outages and Maintenance | 0.68 | 0.73 | **0.70** | 66 |
| Technical Support | 0.55 | 0.72 | **0.62** | 473 |
| Customer Service | 0.43 | 0.59 | 0.49 | 241 |
| IT Support | 0.57 | 0.39 | 0.46 | 194 |
| Product Support | 0.51 | 0.42 | 0.46 | 308 |
| Sales and Pre-Sales | 0.74 | 0.33 | 0.45 | 52 |
| Human Resources | 0.67 | 0.29 | 0.40 | 35 |
| Returns and Exchanges | 0.65 | 0.27 | 0.38 | 82 |
| General Inquiry | 0.67 | 0.09 | 0.15 | 23 |

### Learning Curve

![Training and Validation Learning Curve](artifacts/learning_curve.png)

---

## Project Structure

```text
support-ticket-router/
├── .github/workflows/ci.yml     # GitHub Actions CI running pytest
├── artifacts/                   # Model artifacts (only learning_curve.png tracked in Git)
├── configs/config.yaml          # Centralized paths, splits, columns_to_drop, hyperparameters
├── scripts/
│   ├── prepare_data.py          # Clean + dedup + stratified split
│   ├── train.py                 # Fine-tune DistilBERT and save artifacts
│   └── evaluate.py              # Evaluate saved checkpoint on test split
├── serving/
│   ├── app.py                   # FastAPI app (/health, /predict)
│   └── schemas.py               # Pydantic request/response schemas
├── src/
│   ├── config.py                # YAML config loader
│   ├── data/
│   │   ├── clean.py             # Filtering, column dropping, dedup, splitting
│   │   ├── text.py              # Shared pure-Python subject + body formatter
│   │   └── dataset.py           # TicketDataset, label_map builder, dynamic collate_fn
│   ├── inference/predictor.py   # Loads artifacts once at startup for inference
│   ├── model/classifier.py      # DistilBERT sequence classification wrapper
│   └── training/
│       ├── metrics.py           # Macro F1, classification report, confusion matrix, plot
│       └── trainer.py           # Train/val loops and best-checkpoint saving
├── tests/
│   ├── test_api.py              # /health and /predict contract tests
│   └── test_data.py             # Text formatting, label_map, dataset, collate_fn tests
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

---

## Installation & Setup

### 1. Clone the Repository & Prepare Artifacts

```bash
git clone <your-repo-url>
cd support-ticket-router
```

Place the raw dataset at `data/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv`, then run `prepare_data.py` and `train.py` (or place your pre-trained `artifacts/` bundle inside `artifacts/`).

### 2. Create Environment & Install Dependencies (CPU-Only PyTorch)

```bash
python3.11 -m venv .venv
source .venv/bin/activate

pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install transformers "fastapi[standard]" httpx pyyaml pandas scikit-learn matplotlib pytest
```

Run the test suite:

```bash
pytest -v
```

---

## Running the API (FastAPI)

```bash
uvicorn serving.app:app --reload
```

Interactive Swagger UI is available at: **`http://127.0.0.1:8000/docs`**

- `GET /health` — returns `{"status": "ok"}`.
- `POST /predict` — returns the predicted department and confidence score.

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "subject": "Cannot reset my password",
    "body": "I clicked the reset link multiple times but nothing happens."
  }'
```

### Illustrative Response Shape

```json
{
  "queue": "Technical Support",
  "confidence": 0.9123
}
```

---

## Running with Docker

The `Dockerfile` uses `python:3.11-slim` with CPU-only PyTorch and excludes `data/`, `tests/`, `scripts/`, `pandas`, `scikit-learn`, and `matplotlib` from the serving container.

```bash
docker build -t support-ticket-router .
docker run -p 8000:8000 support-ticket-router
```

---

## Design Decisions & Trade-offs

- **Shared `text.py` (pure Python):** Eliminates training-serving skew without pulling `pandas` into the serving runtime.
- **Dynamic Padding (`collate_fn`):** Pads each batch only to its longest sequence instead of always padding to `256`, saving memory and compute.
- **Macro F1 as Primary Metric:** Gives equal weight to minority departments (e.g., `General Inquiry`, `Human Resources`) rather than letting large classes dominate like accuracy.
- **Load Once at Startup:** `TicketPredictor` is loaded once inside FastAPI's `lifespan` handler to keep per-request latency low.
- **Baseline → BiLSTM → DistilBERT:** Started with a fast baseline to validate the pipeline before moving to a pretrained Transformer when the scratch BiLSTM overfit.

---

## Limitations & Future Improvements

### Current Limitations

- **Class imbalance:** Small classes like `General Inquiry` (23 test samples) have low recall and pull down Macro F1.
- **Training duration:** DistilBERT was trained for only 4 epochs; the validation curve was still improving at epoch 4.
- **No confidence fallback:** Low-confidence predictions currently return the top class directly without routing to manual review.

### Planned Improvements

- Train DistilBERT longer (6–8 epochs) with a learning rate warmup/decay schedule and evaluate focal/weighted loss.
- Add a configurable **confidence threshold fallback** in `/predict` (e.g., flag low-confidence tickets for manual review).
- Add **model versioning** and structured logging/monitoring for production drift.

---

## License & Contact

- **Code License:** Recommended **MIT License** for repository source code (add a `LICENSE` file before publishing).
- **Dataset License:** `Tobi-Bueck/customer-support-tickets` is licensed under **CC BY-NC 4.0** (non-commercial use only).
