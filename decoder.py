"""
decoder.py — Answer generator using deepseek-ai/DeepSeek-R1-Distill-Qwen-7B (8-bit).

Includes a SymPy-based computational block triggered by [CALC: ...] stop-sequences.
Includes a RAG mismatch fallback triggered by the [RAG_MISMATCH] stop-sequence.

Pipeline
--------
1. Build a chat prompt from query + section + RAG context.
2. Generate tokens. A custom StoppingCriteria halts generation the moment a
   [CALC: ...] block is closed with ']', or [RAG_MISMATCH] is emitted.
3a. If [RAG_MISMATCH]: perform a global RAG search and retry (up to MAX_RAG_RETRIES).
    On the 3rd mismatch: generate unconditionally without any context.
3b. If [CALC: ...]: extract the SymPy expression, evaluate it, inject the result.
4. Resume generation with the enriched context.
5. Repeat steps 2-4 up to MAX_CALC_ITERATIONS times, then return.

Model storage
-------------
The 7B weights are large (~14 GB fp16). HuggingFace's built-in cache
(~/.cache/huggingface/hub/) is used for the model itself.
Only the tokenizer is saved to ./models/decoder/ as a local marker so that
subsequent runs skip the slow tokenizer download.

Public API
----------
generate_answer(query, section, context_chunks) -> str
"""

import os
import re

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_PATH = "./models/decoder"          # tokenizer marker only
MAX_CALC_ITERATIONS = 6                  # max CALC loops per query
MAX_NEW_TOKENS = 1500                    # per generation step (DeepSeek-R1 needs room for <think>)
MAX_RAG_RETRIES = 2                      # max mismatch retries (3 total attempts)

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
Ты — опытный преподаватель математики. Решай задачи подробно, пошагово, на РУССКОМ языке.

══ ПРАВИЛА ВЫЧИСЛИТЕЛЬНОГО БЛОКА ══════════════════════════════════
Когда нужно выполнить точное математическое вычисление:
  1. Напиши строку вида:  [CALC: <sympy_выражение>]
  2. Сразу после закрывающей скобки ] — ОСТАНОВИСЬ. Не пиши ничего дальше.
  3. Система автоматически вычислит результат и вернёт его как:
     [Результат: <значение>]
  4. Затем продолжай объяснение, опираясь на полученный результат.

══ ДОСТУПНЫЕ ФУНКЦИИ В CALC ════════════════════════════════════════
Переменные x y z t n k a b c m p q r уже объявлены как Symbol.
Доступны все функции SymPy:
  diff(f, x)                    — производная f по x
  diff(f, x, n)                 — производная n-го порядка
  integrate(f, x)               — неопределённый интеграл
  integrate(f, (x, a, b))       — определённый интеграл от a до b
  solve(eq, x)                  — решение уравнения eq = 0
  solve([eq1, eq2], [x, y])     — система уравнений
  limit(f, x, a)                — предел при x → a
  simplify(expr)                — упрощение выражения
  expand(expr)                  — раскрытие скобок
  factor(expr)                  — факторизация
  Matrix([[...], [...]])        — матрица
  det(M)                        — определитель
  M.inv()                       — обратная матрица
  M.eigenvals()                 — собственные значения
  factorial(n)                  — n!
  binomial(n, k)                — C(n, k)
  gcd(a, b),  lcm(a, b)         — НОД, НОК
  sqrt(x), Rational(p, q)       — √x, дробь p/q
  sin, cos, tan, exp, log, pi, E, oo

══ ПРИМЕР ══════════════════════════════════════════════════════════
Задача: Найди производную f(x) = x²·sin(x) в точке x = 0.
Решение:
По правилу произведения: $(x^2 \\sin x)' = 2x\\sin x + x^2 \\cos x$.
Вычислю точное значение при x = 0:
[CALC: diff(x**2 * sin(x), x).subs(x, 0)]
[Результат: 0]
Таким образом, $f'(0) = 0$.

══ ФОРМАТИРОВАНИЕ ══════════════════════════════════════════════════
- Формулы в LaTeX: $формула$ (inline) или $$формула$$ (отдельной строкой).
- Структурируй решение по шагам (Шаг 1, Шаг 2, …).
- В конце давай чёткий итог: «**Ответ:** …».

══ ПРАВИЛО НЕСООТВЕТСТВИЯ КОНТЕКСТА ════════════════════════════════
Если блок «📚 Справочная информация» присутствует, но явно не относится
к теме задачи (например, в задаче — геометрия, а в подсказках — только
теория вероятностей или линейная алгебра), напиши ровно одну строку:
  [RAG_MISMATCH]
и немедленно ОСТАНОВИСЬ. Не добавляй никакого текста дальше.
Система автоматически подберёт более подходящий контекст.
Если же справочная информация хотя бы частично относится к теме задачи
или справочная информация вообще отсутствует — просто решай задачу,
игнорируя это правило.
"""


# ── SymPy executor ─────────────────────────────────────────────────────────────
def _execute_sympy(code: str) -> str:
    """
    Safely evaluate a SymPy expression string.

    Pre-declares common symbols and exposes the full sympy namespace.
    Returns the string representation of the result, or an error message.
    """
    import sympy
    from sympy import symbols

    # Pre-declare common symbols
    x, y, z, t, n, k, a, b, c, m, p, q, r = symbols(
        "x y z t n k a b c m p q r"
    )

    namespace = {name: obj for name, obj in sympy.__dict__.items() if not name.startswith("_")}
    namespace.update(
        {
            "__builtins__": {},
            "x": x, "y": y, "z": z, "t": t,
            "n": n, "k": k, "a": a, "b": b,
            "c": c, "m": m, "p": p, "q": q, "r": r,
        }
    )

    try:
        result = eval(code.strip(), namespace)  # noqa: S307
        return str(result)
    except Exception as exc:  # noqa: BLE001
        return f"Ошибка вычисления: {exc}"


# ── Stopping criteria ──────────────────────────────────────────────────────────
#
# ВАЖНО: оба стоппера используют инкрементальный буфер.
# Старый подход decode(ALL_tokens) на каждом шаге давал O(n²) операций:
# при 1000 токенах — 500 000 decode-вызовов, GPU ждал CPU между каждым
# токеном → utilization 0%, скорость 2-3 tok/s вместо 20-40 tok/s.
# Новый подход: декодируем только НОВЫЕ токены, буфер ограничен 300 симв.

_STOPPER_BUFFER_CHARS = 300   # достаточно для самого длинного паттерна


class _CalcBlockStopper(StoppingCriteria):
    """
    Halt generation as soon as a [CALC: ...] block is closed with ']'.

    Uses an incremental text buffer (O(1) per call) instead of decoding
    all generated tokens on every step (which was O(n²)).
    """

    def __init__(self, tokenizer, input_length: int) -> None:
        self.tokenizer   = tokenizer
        self.input_length = input_length
        self._prev_len   = 0        # number of generated tokens decoded so far
        self._buf        = ""       # rolling text buffer

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs,
    ) -> bool:
        generated_ids = input_ids[0][self.input_length:]
        n = len(generated_ids)
        if n == 0:
            return False

        # Decode only the tokens added since the last call
        if n > self._prev_len:
            new_text = self.tokenizer.decode(
                generated_ids[self._prev_len:], skip_special_tokens=True
            )
            self._buf += new_text
            self._prev_len = n

        # Keep buffer bounded — large enough to hold any pattern
        if len(self._buf) > _STOPPER_BUFFER_CHARS:
            self._buf = self._buf[-_STOPPER_BUFFER_CHARS:]

        if "[CALC:" in self._buf:
            after_tag = self._buf[self._buf.rfind("[CALC:"):]
            if "]" in after_tag:
                return True

        return False


class _RagMismatchStopper(StoppingCriteria):
    """
    Halt generation as soon as [RAG_MISMATCH] appears in the output.

    Uses the same incremental buffer approach as _CalcBlockStopper.
    """

    def __init__(self, tokenizer, input_length: int) -> None:
        self.tokenizer    = tokenizer
        self.input_length = input_length
        self._prev_len    = 0
        self._buf         = ""

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs,
    ) -> bool:
        generated_ids = input_ids[0][self.input_length:]
        n = len(generated_ids)
        if n == 0:
            return False

        if n > self._prev_len:
            new_text = self.tokenizer.decode(
                generated_ids[self._prev_len:], skip_special_tokens=True
            )
            self._buf += new_text
            self._prev_len = n

        if len(self._buf) > _STOPPER_BUFFER_CHARS:
            self._buf = self._buf[-_STOPPER_BUFFER_CHARS:]

        return "[RAG_MISMATCH]" in self._buf


# ── Lazy-loaded model ──────────────────────────────────────────────────────────
_tokenizer = None
_model = None


def _ensure_loaded() -> None:
    global _tokenizer, _model

    if _tokenizer is not None:
        return

    # ── GPU diagnostics ───────────────────────────────────────────────────────
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        print(f"[Decoder] GPU detected: {gpu_name} ({gpu_mem} GB VRAM)")
    else:
        print(
            "[Decoder] ⚠️  CUDA недоступен — модель будет загружена на CPU.\n"
            "           Генерация займёт несколько минут вместо секунд.\n"
            "           Переустановите PyTorch с CUDA-поддержкой:\n"
            "           py -m pip install --pre torch --index-url "
            "https://download.pytorch.org/whl/nightly/cu128 --upgrade"
        )

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tokenizer_cfg = os.path.join(MODEL_PATH, "tokenizer_config.json")
    if os.path.exists(tokenizer_cfg):
        print(f"[Decoder] Loading tokenizer from {MODEL_PATH} …")
        tok_src = MODEL_PATH
    else:
        print(
            f"[Decoder] First run — downloading {MODEL_NAME} from HuggingFace.\n"
            "          Model weights (~14 GB) are cached by HuggingFace. "
            "This happens only once."
        )
        tok_src = MODEL_NAME

    _tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)

    # ── Quantisation config ───────────────────────────────────────────────────
    # Use float16 on GPU, float32 on CPU (float16 is unsupported on CPU)
    compute_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    print("[Decoder] Loading model with 4-bit quantization (nf4) …")
    # device_map="auto" на Blackwell (sm_120) некорректно оценивает память
    # и сбрасывает часть слоёв на CPU → ошибка bitsandbytes.
    # {"": 0} принудительно помещает все слои на GPU 0.
    device_map = {"": 0} if torch.cuda.is_available() else "cpu"
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant_cfg,
        device_map=device_map,
        trust_remote_code=True,
        dtype=compute_dtype,
    )
    _model.eval()

    # Save tokenizer locally so next run is faster
    if tok_src != MODEL_PATH:
        os.makedirs(MODEL_PATH, exist_ok=True)
        _tokenizer.save_pretrained(MODEL_PATH)
        print(f"[Decoder] Tokenizer saved to {MODEL_PATH}")

    device_label = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    print(f"[Decoder] Model ready. Device: {device_label}")


# ── Prompt builder ─────────────────────────────────────────────────────────────
def _build_messages(
    query: str,
    section: str,
    context_chunks: list[str],
) -> list[dict]:
    context_block = ""
    if context_chunks:
        # Truncate each chunk to avoid huge context length OOMs
        max_chunk_len = 1000
        truncated_chunks = [
            c[:max_chunk_len] + "..." if len(c) > max_chunk_len else c
            for c in context_chunks
        ]
        lines = "\n".join(f"  [{i+1}] {c}" for i, c in enumerate(truncated_chunks))
        context_block = f"\n\n📚 Справочная информация:\n{lines}\n"

    user_content = (
        f"Раздел математики: **{section}**\n"
        f"{context_block}\n"
        f"**Задача:** {query}"
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]


# ── Generation loop ────────────────────────────────────────────────────────────
def _generate_loop(
    prompt_text: str,
    check_mismatch: bool = True,
) -> tuple[str, bool]:
    """
    Run the generate → detect CALC → execute → inject → continue loop.
    Optionally detects [RAG_MISMATCH] on the very first generation step.

    Parameters
    ----------
    prompt_text     : Full prompt string passed to the model.
    check_mismatch  : If True, activates _RagMismatchStopper on iteration 0.
                      Should be False on the final forced-answer attempt.

    Returns
    -------
    (accumulated_text, mismatch_detected)
        mismatch_detected is True only when [RAG_MISMATCH] was emitted on
        the first step and check_mismatch was True.
    """
    current_text = prompt_text
    accumulated = ""

    for iteration in range(MAX_CALC_ITERATIONS + 1):
        inputs = _tokenizer(current_text, return_tensors="pt").to(_model.device)
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask
        input_len = input_ids.shape[1]

        print(f"[Decoder] Iteration {iteration}: input_len={input_len} tokens, "
              f"max_new={MAX_NEW_TOKENS}")

        # On the first step, optionally also watch for [RAG_MISMATCH]
        stoppers: list[StoppingCriteria] = [_CalcBlockStopper(_tokenizer, input_len)]
        if check_mismatch and iteration == 0:
            stoppers.append(_RagMismatchStopper(_tokenizer, input_len))
        stopping = StoppingCriteriaList(stoppers)

        # Free fragmented VRAM before generation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with torch.no_grad():
            output_ids = _model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                stopping_criteria=stopping,
                do_sample=False,
                temperature=None,
                top_p=None,
                repetition_penalty=1.1,
                pad_token_id=_tokenizer.eos_token_id,
            )

        new_ids = output_ids[0][input_len:]
        new_text = _tokenizer.decode(new_ids, skip_special_tokens=True)
        accumulated += new_text

        # Check for RAG mismatch signal on the first step only
        if check_mismatch and iteration == 0 and "[RAG_MISMATCH]" in new_text:
            print("[Decoder] [RAG_MISMATCH] signal detected.")
            return accumulated, True

        # Check for a [CALC: ...] block in this generation step
        calc_match = re.search(r"\[CALC:\s*(.*?)\]", new_text, re.DOTALL)

        if calc_match and iteration < MAX_CALC_ITERATIONS:
            expr = calc_match.group(1).strip()
            print(f"[Decoder] CALC #{iteration + 1}: {expr}")
            result = _execute_sympy(expr)
            print(f"[Decoder] Result : {result}")

            injection = f"\n[Результат: {result}]\n"
            accumulated += injection

            # Rebuild context: full decoded output + injected result
            current_text = _tokenizer.decode(output_ids[0], skip_special_tokens=True) + injection
        else:
            # No more CALC blocks — generation is complete
            break

    return accumulated, False


def _clean(text: str) -> str:
    """Strip <think> reasoning blocks and normalise whitespace."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Public API ─────────────────────────────────────────────────────────────────
def generate_answer(
    query: str,
    section: str,
    context_chunks: list[str],
) -> str:
    """
    Generate a step-by-step math answer with optional SymPy computation.

    RAG mismatch fallback
    ---------------------
    If the decoder emits [RAG_MISMATCH] on its first token step, a global
    search across all RAG documents is performed and generation is retried.
    After MAX_RAG_RETRIES mismatches the final attempt runs without any
    context so the model always produces an answer.

    Parameters
    ----------
    query          : User's math question.
    section        : Math section identified by the encoder.
    context_chunks : Relevant text snippets from the RAG module.

    Returns
    -------
    str
        Formatted answer in Markdown + LaTeX.
    """
    _ensure_loaded()

    current_chunks = list(context_chunks)
    raw = ""  # will be set inside the loop

    for attempt in range(MAX_RAG_RETRIES + 1):       # attempts: 0, 1, 2
        is_last_attempt = (attempt == MAX_RAG_RETRIES)

        messages = _build_messages(query, section, current_chunks)
        prompt_text = _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # On the last attempt disable mismatch check → always get an answer
        raw, mismatch = _generate_loop(
            prompt_text, check_mismatch=not is_last_attempt
        )

        if not mismatch:
            return _clean(raw)

        print(
            f"[Decoder] RAG mismatch — attempt {attempt + 1}/{MAX_RAG_RETRIES + 1}. "
            "Retrying with broader context..."
        )

        if attempt < MAX_RAG_RETRIES - 1:
            # Global search across ALL documents (no section filter)
            from embedding import retrieve_global  # deferred to avoid circular import
            current_chunks = retrieve_global(query, top_k=5)
            print(f"[Decoder] Global RAG retrieved {len(current_chunks)} chunks.")
        else:
            # Next (final) attempt: generate with no context at all
            current_chunks = []
            print("[Decoder] Final attempt: generating without RAG context.")

    # Unreachable in practice — the last iteration always returns above
    return _clean(raw)


# ── Standalone inference test ──────────────────────────────────────────────────
if __name__ == "__main__":
    TEST = {
        "query": "Найди производную функции f(x) = x^2 · sin(x) в точке x = 0",
        "section": "Математический анализ",
        "context_chunks": [
            "Правила дифференцирования: (f·g)' = f'g + fg' (правило произведения).",
            "Таблица производных: (xⁿ)' = nxⁿ⁻¹, (sin x)' = cos x, (cos x)' = −sin x.",
        ],
    }

    print("=" * 60)
    print("  Decoder — Inference Test")
    print("=" * 60)
    print(f"Query: {TEST['query']}\n")

    answer = generate_answer(**TEST)
    print("Answer:\n")
    print(answer)
