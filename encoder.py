"""
encoder.py — Math topic classifier using cointegrated/rubert-tiny2.

Uses cosine similarity between the query embedding and class-label embeddings
to perform zero-shot classification into math sections and task types.

First run  : downloads model from HuggingFace, saves to ./models/encoder/
Subsequent : loads directly from ./models/encoder/

Public API
----------
classify(query: str) -> dict
    Returns {"section": str, "confidence": float}
"""

import os

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_NAME = "cointegrated/rubert-tiny2"
MODEL_PATH = "./models/encoder"

# ── Class definitions ──────────────────────────────────────────────────────────
# Each section maps to a list of short representative descriptions.
# The query embedding is compared (cosine sim) against all of them;
# the highest score wins.
MATH_SECTIONS: dict[str, list[str]] = {
    "Алгебраические уравнения": [
        "алгебраические уравнения уравнение корень многочлен алгебраический квадратное кубическое возвратное иррациональное",
        "дискриминант теорема виета метод подстановки теорема безу",
    ],
    "Аналитическая геометрия": [
        "прямая плоскость вектор координата линия кривая окружность эллипс",
        "гипербола кривая второго порядка скалярное произведение векторное произведение нормаль",
    ],
    "Интегральные уравнения": [
        "интегральное уравнение ядро фредгольм вольтерра резольвента",
        "фредгольма первого рода сингулярное особое ядро",
    ],
    "Линейная алгебра": [
        "матрица определитель вектор линейное пространство собственный",
        "детерминант система линейных уравнений метод гаусса метод крамера квадратичная форма билинейная",
    ],
    "Обыкновенные дифференциальные уравнения": [
        "дифференциальное уравнение производная коши однородное линейное",
        "первого порядка разделяющимися переменными бернулли риккати краевая задача граничные условия",
    ],
    "Уравнения с частными производными": [
        "частных производных волновое теплопроводности лапласа фурье",
        "струна д'аламбер уравнение тепла гармоническая функция пуассона разделение переменных",
    ],
    "Функциональные уравнения": [
        "функциональное уравнение коши йенсена выпуклость пекера",
    ],
    "Прочее": [
        "математика задача вычислить пример ответ решение",
    ],
}

# ── Helpers ────────────────────────────────────────────────────────────────────
def _mean_pool(model_output, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings, ignoring padding."""
    token_emb = model_output.last_hidden_state  # (B, T, H)
    mask = attention_mask.unsqueeze(-1).expand(token_emb.size()).float()
    return torch.sum(token_emb * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


def _embed(text: str, tokenizer, model) -> torch.Tensor:
    """Return an L2-normalised embedding vector for *text*."""
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=512, padding=True
    ).to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
    emb = _mean_pool(outputs, inputs["attention_mask"])
    return F.normalize(emb, p=2, dim=1)  # (1, H)


# ── Lazy model loading ─────────────────────────────────────────────────────────
_tokenizer = None
_model = None


def _ensure_loaded() -> None:
    global _tokenizer, _model
    if _tokenizer is not None:
        return

    if os.path.exists(MODEL_PATH) and os.listdir(MODEL_PATH):
        print(f"[Encoder] Loading model from local path: {MODEL_PATH}")
        src = MODEL_PATH
    else:
        print(f"[Encoder] Downloading {MODEL_NAME} from HuggingFace …")
        src = MODEL_NAME

    _tokenizer = AutoTokenizer.from_pretrained(src)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _model = AutoModel.from_pretrained(src).to(device)
    _model.eval()

    # Persist to local path on first download
    if src != MODEL_PATH:
        os.makedirs(MODEL_PATH, exist_ok=True)
        _tokenizer.save_pretrained(MODEL_PATH)
        _model.save_pretrained(MODEL_PATH)
        print(f"[Encoder] Model saved to {MODEL_PATH}")


# ── Public API ─────────────────────────────────────────────────────────────────
def classify(query: str) -> dict:
    """
    Classify a math query into a section.

    Parameters
    ----------
    query : str
        User's math question (Russian or English).

    Returns
    -------
    dict
        {
          "section":    str,   # e.g. "Математический анализ"
          "confidence": float  # cosine similarity score [0, 1]
        }
    """
    _ensure_loaded()

    q_emb = _embed(query, _tokenizer, _model)

    # ── Step 1: find the best section ─────────────────────────────────────────
    best_section, best_score = "Прочее", -1.0
    for section, descriptions in MATH_SECTIONS.items():
        for desc in descriptions:
            score = F.cosine_similarity(q_emb, _embed(desc, _tokenizer, _model)).item()
            if score > best_score:
                best_score = score
                best_section = section

    return {
        "section": best_section,
        "confidence": round(best_score, 4),
    }


# ── Standalone inference test ──────────────────────────────────────────────────
if __name__ == "__main__":
    TEST_QUERIES = [
        "Найди производную функции f(x) = x^2 * sin(x)",
        "Реши квадратное уравнение x^2 - 5x + 6 = 0",
        "Найди площадь треугольника со сторонами 3, 4, 5",
        "Какова вероятность выпадения орла ровно 2 раза из 3 подбрасываний?",
        "Найди определитель матрицы [[1,2],[3,4]]",
        "Найди НОД(252, 105)",
        "Найди среднее и дисперсию набора: 2, 4, 4, 4, 5, 5, 7, 9",
    ]

    print("=" * 60)
    print("  Encoder — Inference Test")
    print("=" * 60)
    for q in TEST_QUERIES:
        result = classify(q)
        print(f"\nQuery : {q}")
        print(f"  Section    : {result['section']}")
        print(f"  Confidence : {result['confidence']}")
