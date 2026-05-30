"""
embedding.py — Embedding model + FAISS RAG using intfloat/multilingual-e5-base.

Builds a vector index from synthetic math documents and retrieves the most
relevant chunks for any incoming query.

First run  : downloads model, builds FAISS index, saves both to disk.
Subsequent : loads model from ./models/embedding/, index from ./rag_index/.

Notes
-----
* multilingual-e5-base requires prefixes:
    - "query: "   for queries
    - "passage: " for index documents
* FAISS IndexFlatIP (inner product) == cosine sim when vectors are L2-normalised.

Public API
----------
retrieve(query, section="", top_k=3) -> list[str]
retrieve_global(query, top_k=5) -> list[str]
"""

import json
import os

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_NAME = "intfloat/multilingual-e5-base"
MODEL_PATH = "./models/embedding"
INDEX_PATH = "./rag_index"

# ── Synthetic math knowledge base (35 hand-crafted chunks) ────────────────────
SYNTHETIC_DOCUMENTS = [
    # ── Алгебра ────────────────────────────────────────────────────────────────
    {
        "section": "Алгебра",
        "text": (
            "Квадратное уравнение ax^2 + bx + c = 0 решается через дискриминант "
            "D = b^2 - 4ac. Корни: x = (-b +- sqrt(D)) / (2a). "
            "D > 0 — два действительных корня; D = 0 — один корень; D < 0 — нет действительных корней."
        ),
    },
    {
        "section": "Алгебра",
        "text": (
            "Формулы сокращённого умножения: "
            "(a+b)^2 = a^2 + 2ab + b^2; "
            "(a-b)^2 = a^2 - 2ab + b^2; "
            "(a+b)(a-b) = a^2 - b^2; "
            "(a+b)^3 = a^3 + 3a^2b + 3ab^2 + b^3."
        ),
    },
    {
        "section": "Алгебра",
        "text": (
            "Системы линейных уравнений: метод подстановки, метод сложения, метод Крамера. "
            "Метод Крамера: x = D_x/D, y = D_y/D, где D — определитель матрицы коэффициентов."
        ),
    },
    {
        "section": "Алгебра",
        "text": (
            "Неравенства: при умножении на отрицательное число знак меняется. "
            "Квадратное неравенство решается через корни и знак коэффициента a."
        ),
    },
    {
        "section": "Алгебра",
        "text": (
            "Прогрессии: арифметическая — a_n = a_1 + (n-1)d; сумма S_n = n(a_1+a_n)/2. "
            "Геометрическая — b_n = b_1 * q^(n-1); сумма S_n = b_1*(1-q^n)/(1-q)."
        ),
    },
    # ── Математический анализ ──────────────────────────────────────────────────
    {
        "section": "Математический анализ",
        "text": (
            "Правила дифференцирования: "
            "(f*g)' = f'g + fg' (произведение); "
            "(f/g)' = (f'g - fg')/g^2 (частное); "
            "(f(g(x)))' = f'(g(x))*g'(x) (сложная функция/цепочка)."
        ),
    },
    {
        "section": "Математический анализ",
        "text": (
            "Таблица производных: "
            "(x^n)' = n*x^(n-1); (e^x)' = e^x; (ln x)' = 1/x; "
            "(sin x)' = cos x; (cos x)' = -sin x; (tan x)' = 1/cos^2(x); "
            "(arcsin x)' = 1/sqrt(1-x^2); (arctan x)' = 1/(1+x^2)."
        ),
    },
    {
        "section": "Математический анализ",
        "text": (
            "Интегрирование по частям: integral(u dv) = uv - integral(v du). "
            "Метод подстановки: integral(f(g(x))*g'(x) dx) = F(g(x)) + C. "
            "Табличные интегралы: integral(x^n dx) = x^(n+1)/(n+1)+C; "
            "integral(e^x dx) = e^x+C; integral(sin x dx) = -cos x+C."
        ),
    },
    {
        "section": "Математический анализ",
        "text": (
            "Замечательные пределы: lim(x->0) sin(x)/x = 1; "
            "lim(n->inf)(1+1/n)^n = e. "
            "Правило Лопиталя: при 0/0 или inf/inf: lim f/g = lim f'/g'."
        ),
    },
    {
        "section": "Математический анализ",
        "text": (
            "Исследование функции: область определения, монотонность (f'>0 — возрастает), "
            "экстремумы (f'=0, смена знака), выпуклость (f''>0), точки перегиба (f''=0)."
        ),
    },
    {
        "section": "Математический анализ",
        "text": (
            "Ряд Маклорена: e^x = 1 + x + x^2/2! + x^3/3! + ...; "
            "sin x = x - x^3/3! + x^5/5! - ...; "
            "cos x = 1 - x^2/2! + x^4/4! - ..."
        ),
    },
    # ── Геометрия ──────────────────────────────────────────────────────────────
    {
        "section": "Геометрия",
        "text": (
            "Площади: треугольник S = 1/2*a*h = 1/2*a*b*sin(C); "
            "формула Герона: S = sqrt(p*(p-a)*(p-b)*(p-c)), p=(a+b+c)/2; "
            "круг S = pi*r^2; трапеция S = (a+b)*h/2."
        ),
    },
    {
        "section": "Геометрия",
        "text": (
            "Теорема Пифагора: a^2 + b^2 = c^2 (c — гипотенуза). "
            "Применяется для нахождения стороны прямоугольного треугольника."
        ),
    },
    {
        "section": "Геометрия",
        "text": (
            "Объёмы: куб V=a^3; параллелепипед V=abc; "
            "цилиндр V=pi*r^2*h; конус V=1/3*pi*r^2*h; шар V=4/3*pi*r^3. "
            "Площадь поверхности шара S=4*pi*r^2."
        ),
    },
    {
        "section": "Геометрия",
        "text": (
            "Тригонометрия: sin^2(a)+cos^2(a)=1; "
            "sin(a+b)=sin(a)cos(b)+cos(a)sin(b); "
            "cos(a+b)=cos(a)cos(b)-sin(a)sin(b); "
            "sin(2a)=2*sin(a)*cos(a); cos(2a)=cos^2(a)-sin^2(a)."
        ),
    },
    {
        "section": "Геометрия",
        "text": (
            "Теорема косинусов: c^2 = a^2 + b^2 - 2ab*cos(C). "
            "Теорема синусов: a/sin(A) = b/sin(B) = c/sin(C) = 2R."
        ),
    },
    # ── Теория вероятностей ────────────────────────────────────────────────────
    {
        "section": "Теория вероятностей",
        "text": (
            "Классическая вероятность: P(A) = m/n, "
            "m — благоприятных, n — всех равновозможных исходов. "
            "P(A_bar) = 1 - P(A)."
        ),
    },
    {
        "section": "Теория вероятностей",
        "text": (
            "Сложение: P(A или B) = P(A) + P(B) - P(A и B). "
            "Умножение: P(A и B) = P(A)*P(B|A). "
            "Независимые события: P(A и B) = P(A)*P(B)."
        ),
    },
    {
        "section": "Теория вероятностей",
        "text": (
            "Комбинаторика: перестановки P_n = n!; "
            "размещения A_n^k = n!/(n-k)!; "
            "сочетания C_n^k = n!/(k!(n-k)!). "
            "Бином Ньютона: (a+b)^n = sum C_n^k * a^(n-k) * b^k."
        ),
    },
    {
        "section": "Теория вероятностей",
        "text": (
            "Формула Бернулли: P(X=k) = C_n^k * p^k * (1-p)^(n-k). "
            "M(X) = n*p; D(X) = n*p*(1-p)."
        ),
    },
    # ── Линейная алгебра ───────────────────────────────────────────────────────
    {
        "section": "Линейная алгебра",
        "text": (
            "Определитель 2x2: det[[a,b],[c,d]] = ad - bc. "
            "Определитель 3x3 раскладывается по строке: "
            "det(A) = sum a_1j * (-1)^(1+j) * M_1j."
        ),
    },
    {
        "section": "Линейная алгебра",
        "text": (
            "Обратная матрица: A^(-1) = adj(A)/det(A). "
            "Существует только при det(A) != 0."
        ),
    },
    {
        "section": "Линейная алгебра",
        "text": (
            "Метод Гаусса: расширенная матрица [A|b] приводится к ступенчатому виду. "
            "Система совместна при rank(A) = rank([A|b])."
        ),
    },
    {
        "section": "Линейная алгебра",
        "text": (
            "Собственные значения: det(A - lambda*I) = 0. "
            "Собственные векторы: (A - lambda*I)*v = 0. "
            "Диагонализация: A = P*D*P^(-1)."
        ),
    },
    {
        "section": "Линейная алгебра",
        "text": (
            "Скалярное произведение: a.b = |a||b|cos(theta) = a1*b1 + a2*b2 + a3*b3. "
            "Длина вектора: |a| = sqrt(a1^2+a2^2+a3^2)."
        ),
    },
    # ── Теория чисел ──────────────────────────────────────────────────────────
    {
        "section": "Теория чисел",
        "text": (
            "Алгоритм Евклида: НОД(a, b) = НОД(b, a mod b). "
            "НОК(a, b) = a * b / НОД(a, b)."
        ),
    },
    {
        "section": "Теория чисел",
        "text": (
            "Признаки делимости: на 2 — чётная последняя цифра; "
            "на 3 — сумма цифр кратна 3; на 9 — сумма цифр кратна 9; "
            "на 5 — последняя цифра 0 или 5."
        ),
    },
    {
        "section": "Теория чисел",
        "text": (
            "Простые числа: делятся только на 1 и само число. "
            "Любое n>1 единственным образом разложимо в произведение простых."
        ),
    },
    {
        "section": "Теория чисел",
        "text": (
            "Сравнения по модулю: a ≡ b (mod m) если m|(a-b). "
            "Малая теорема Ферма: a^(p-1) ≡ 1 (mod p) для простого p."
        ),
    },
    # ── Статистика ─────────────────────────────────────────────────────────────
    {
        "section": "Статистика",
        "text": (
            "Среднее: x_bar = sum(x_i)/n. "
            "Медиана — серединное значение упорядоченной выборки. "
            "Мода — наиболее часто встречающееся значение."
        ),
    },
    {
        "section": "Статистика",
        "text": (
            "Дисперсия (генеральная): sigma^2 = sum(x_i - x_bar)^2 / n. "
            "Выборочная (несмещённая): s^2 = sum(x_i - x_bar)^2 / (n-1). "
            "Стандартное отклонение: sigma = sqrt(sigma^2)."
        ),
    },
    {
        "section": "Статистика",
        "text": (
            "Коэффициент корреляции Пирсона: "
            "r = sum((x_i-x_bar)(y_i-y_bar)) / sqrt(sum(x_i-x_bar)^2 * sum(y_i-y_bar)^2). "
            "|r|=1 — идеальная линейная связь; r=0 — нет связи."
        ),
    },
    {
        "section": "Статистика",
        "text": (
            "Линейная регрессия y = bx + a: "
            "b = sum((x_i-x_bar)(y_i-y_bar)) / sum(x_i-x_bar)^2; "
            "a = y_bar - b*x_bar. R^2 — доля объяснённой дисперсии."
        ),
    },
]


# ── Helpers ────────────────────────────────────────────────────────────────────
def _mean_pool(model_output, attention_mask):
    """Mean-pool token embeddings, masking padding tokens."""
    token_emb = model_output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).expand(token_emb.size()).float()
    return torch.sum(token_emb * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


def _embed_batch(texts, tokenizer, model, prefix="passage: ", batch_size=8):
    """Return L2-normalised float32 numpy array of shape (len(texts), dim)."""
    prefixed = [prefix + t for t in texts]
    all_embs = []
    for i in range(0, len(prefixed), batch_size):
        batch = prefixed[i : i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", truncation=True, max_length=512, padding=True
        ).to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
        embs = _mean_pool(outputs, inputs["attention_mask"])
        embs = F.normalize(embs, p=2, dim=1)
        all_embs.append(embs.cpu().numpy())
    return np.vstack(all_embs).astype("float32")


# ── Lazy-loaded globals ────────────────────────────────────────────────────────
_tokenizer = None
_model = None
_index = None
_documents = None


def _ensure_loaded():
    global _tokenizer, _model, _index, _documents

    if _tokenizer is None:
        if os.path.exists(MODEL_PATH) and os.listdir(MODEL_PATH):
            print(f"[Embedding] Loading model from {MODEL_PATH}")
            src = MODEL_PATH
        else:
            print(f"[Embedding] Downloading {MODEL_NAME} from HuggingFace ...")
            src = MODEL_NAME

        _tokenizer = AutoTokenizer.from_pretrained(src)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = AutoModel.from_pretrained(src).to(device)
        _model.eval()

        if src != MODEL_PATH:
            os.makedirs(MODEL_PATH, exist_ok=True)
            _tokenizer.save_pretrained(MODEL_PATH)
            _model.save_pretrained(MODEL_PATH)
            print(f"[Embedding] Model saved to {MODEL_PATH}")

    if _index is None:
        _load_or_build_index()


def _load_or_build_index():
    global _index, _documents
    idx_file = os.path.join(INDEX_PATH, "index.faiss")
    doc_file = os.path.join(INDEX_PATH, "documents.json")

    if os.path.exists(idx_file) and os.path.exists(doc_file):
        print("[Embedding] Loading FAISS index from disk ...")
        _index = faiss.read_index(idx_file)
        with open(doc_file, "r", encoding="utf-8") as f:
            _documents = json.load(f)
        print(f"[Embedding] Loaded {len(_documents)} docs, dim={_index.d}")
    else:
        print("[Embedding] Building FAISS index ...")
        texts = [d["text"] for d in SYNTHETIC_DOCUMENTS]
        embs = _embed_batch(texts, _tokenizer, _model, prefix="passage: ")
        dim = embs.shape[1]
        _index = faiss.IndexFlatIP(dim)
        _index.add(embs)
        _documents = SYNTHETIC_DOCUMENTS
        os.makedirs(INDEX_PATH, exist_ok=True)
        faiss.write_index(_index, idx_file)
        with open(doc_file, "w", encoding="utf-8") as f:
            json.dump(_documents, f, ensure_ascii=False, indent=2)
        print(f"[Embedding] Index built: {len(texts)} docs, dim={dim}")


# ── Public API ─────────────────────────────────────────────────────────────────
def retrieve(query, section="", top_k=2):
    """
    Retrieve the most relevant document chunks for a given query.

    Parameters
    ----------
    query   : str   — User's math question.
    section : str   — Math section hint from encoder (optional).
    top_k   : int   — Number of chunks to return.

    Returns
    -------
    list[str]  — Up to top_k text snippets.
    """
    _ensure_loaded()

    q_emb = _embed_batch([query], _tokenizer, _model, prefix="query: ")
    k_search = min(top_k * 3, len(_documents))
    scores, indices = _index.search(q_emb, k_search)

    boosted = []
    rest = []
    seen = set()

    for idx in indices[0]:
        if idx < 0 or idx >= len(_documents):
            continue
        doc = _documents[idx]
        text = doc["text"]
        if text in seen:
            continue
        seen.add(text)

        if section and doc.get("section") == section:
            boosted.append(text)
        else:
            rest.append(text)

        if len(boosted) + len(rest) >= top_k * 2:
            break

    combined = boosted + rest
    return combined[:top_k]


def retrieve_global(query, top_k=5):
    """
    Retrieve chunks across all sections (global search).
    Used as a fallback when the decoder detects a RAG mismatch.
    """
    return retrieve(query, section="", top_k=top_k)


# ── Standalone inference test ──────────────────────────────────────────────────
if __name__ == "__main__":
    TEST_CASES = [
        ("Найди производную x^2 * sin(x)", "Математический анализ"),
        ("Реши квадратное уравнение x^2 - 5x + 6 = 0", "Алгебра"),
        ("Найди площадь треугольника со сторонами 3, 4, 5", "Геометрия"),
        ("Найди НОД(252, 105)", "Теория чисел"),
    ]

    print("=" * 60)
    print("  Embedding / RAG — Inference Test")
    print("=" * 60)
    for q, s in TEST_CASES:
        chunks = retrieve(q, section=s)
        print(f"\nQuery   : {q}")
        print(f"Section : {s}")
        for i, c in enumerate(chunks, 1):
            print(f"  [{i}] {c[:90]}...")