# src/compare_explain.py
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Tuple

import numpy as np
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

Provider = Literal["openai", "gemini"]

# -----------------------------
# Constantes (tuning)
# -----------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

TOP_K_DEFAULT = 3

# thresholds por chunk (ajuste com seu dataset)
THRESHOLD_EQUIVALENTE = 0.85
THRESHOLD_ALTERADO = 0.65

# quantidade de evidências enviadas para a LLM
MAX_EVIDENCES_PER_DIRECTION = 5  # A→B e B→A
MAX_TEXT_CHARS_PER_EVIDENCE = 900  # para não explodir o prompt


# -----------------------------
# Settings / Environment
# -----------------------------
@dataclass(frozen=True)
class Settings:
    provider: Provider
    api_key: str
    embedding_model: str
    chat_model: str


def _load_env_from_project_root() -> None:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")


def load_settings() -> Settings:
    _load_env_from_project_root()

    provider = os.getenv("ACTIVE_PROVIDER", "").strip().lower()
    if provider not in ("openai", "gemini"):
        raise RuntimeError("ACTIVE_PROVIDER inválido. Use 'openai' ou 'gemini'.")

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        emb_model = os.getenv("OPENAI_EMBEDDING_MODEL", "").strip()
        chat_model = os.getenv("OPENAI_CHAT_MODEL", "").strip()
        if not api_key or not emb_model:
            raise RuntimeError("OPENAI_API_KEY / OPENAI_EMBEDDING_MODEL não definidos no .env")
        if not chat_model:
            raise RuntimeError("OPENAI_CHAT_MODEL não definido no .env")
        return Settings(provider="openai", api_key=api_key, embedding_model=emb_model, chat_model=chat_model)

    # gemini
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    emb_model = os.getenv("GOOGLE_EMBEDDING_MODEL", "").strip()
    chat_model = os.getenv("GOOGLE_CHAT_MODEL", "").strip()
    if not api_key or not emb_model:
        raise RuntimeError("GOOGLE_API_KEY / GOOGLE_EMBEDDING_MODEL não definidos no .env")
    if not chat_model:
        raise RuntimeError("GOOGLE_CHAT_MODEL não definido no .env")
    return Settings(provider="gemini", api_key=api_key, embedding_model=emb_model, chat_model=chat_model)


def build_embeddings(settings: Settings):
    if settings.provider == "openai":
        os.environ["OPENAI_API_KEY"] = settings.api_key
        return OpenAIEmbeddings(model=settings.embedding_model)

    os.environ["GOOGLE_API_KEY"] = settings.api_key
    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)


def build_llm(settings: Settings):
    """
    LLM para gerar explicação baseada nos trechos.
    """
    if settings.provider == "openai":
        os.environ["OPENAI_API_KEY"] = settings.api_key
        return ChatOpenAI(model=settings.chat_model, temperature=0)

    os.environ["GOOGLE_API_KEY"] = settings.api_key
    return ChatGoogleGenerativeAI(model=settings.chat_model, temperature=0)


# -----------------------------
# PDF -> chunks
# -----------------------------
def split_pdf_into_chunks(pdf_path: Path) -> List[str]:
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = splitter.split_documents(docs)
    return [c.page_content.strip() for c in chunks if c.page_content and c.page_content.strip()]


# -----------------------------
# Similaridade por chunks (core)
# -----------------------------
def _embed(emb, chunks: List[str]) -> np.ndarray:
    vectors = emb.embed_documents(chunks)
    return np.array(vectors, dtype=np.float32)


def _normalize_rows(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def _top_k_matches(va: np.ndarray, vb: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Para cada vetor em A, encontra os top-k mais similares em B (cosine).
    Retorna:
      - idx: (lenA, top_k) índices em B
      - scores: (lenA, top_k) scores correspondentes
    """
    va_n = _normalize_rows(va)
    vb_n = _normalize_rows(vb)

    sims = (vb_n @ va_n.T).T  # (lenA, lenB)

    k = min(top_k, sims.shape[1])
    idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    scores = np.take_along_axis(sims, idx, axis=1)

    order = np.argsort(-scores, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    scores = np.take_along_axis(scores, order, axis=1)

    return idx, scores


def classify_chunk(score: float) -> str:
    if score >= THRESHOLD_EQUIVALENTE:
        return "EQUIVALENTE"
    if score >= THRESHOLD_ALTERADO:
        return "ALTERADO"
    return "SEM_CORRESPONDENCIA"


def compare_by_chunks(pdf_a: Path, pdf_b: Path, top_k: int) -> Dict[str, object]:
    settings = load_settings()
    emb = build_embeddings(settings)

    chunks_a = split_pdf_into_chunks(pdf_a)
    chunks_b = split_pdf_into_chunks(pdf_b)

    if not chunks_a:
        raise RuntimeError(f"PDF A não gerou chunks (texto extraível ausente?): {pdf_a}")
    if not chunks_b:
        raise RuntimeError(f"PDF B não gerou chunks (texto extraível ausente?): {pdf_b}")

    va = _embed(emb, chunks_a)
    vb = _embed(emb, chunks_b)

    idx_ab, scores_ab = _top_k_matches(va, vb, top_k=top_k)
    idx_ba, scores_ba = _top_k_matches(vb, va, top_k=top_k)

    def pack(direction: str, src_chunks: List[str], dst_chunks: List[str], idx: np.ndarray, scores: np.ndarray):
        out = []
        for i in range(idx.shape[0]):
            best_j = int(idx[i, 0])
            best_score = float(scores[i, 0])
            out.append(
                {
                    "direction": direction,
                    "src_chunk_index": i,
                    "best_match": {
                        "dst_chunk_index": best_j,
                        "score": best_score,
                        "label": classify_chunk(best_score),
                    },
                    "src_text": src_chunks[i],
                    "best_dst_text": dst_chunks[best_j],
                }
            )
        return out

    return {
        "meta": {
            "approach": "CHUNK_SIMILARITY",
            "pdf_a": str(pdf_a),
            "pdf_b": str(pdf_b),
            "provider": settings.provider,
            "embedding_model": settings.embedding_model,
            "config": {
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "top_k": top_k,
                "thresholds": {
                    "EQUIVALENTE": f">= {THRESHOLD_EQUIVALENTE}",
                    "ALTERADO": f"{THRESHOLD_ALTERADO}–{THRESHOLD_EQUIVALENTE}",
                    "SEM_CORRESPONDENCIA": f"< {THRESHOLD_ALTERADO}",
                },
            },
        },
        "a_to_b": pack("A→B", chunks_a, chunks_b, idx_ab, scores_ab),
        "b_to_a": pack("B→A", chunks_b, chunks_a, idx_ba, scores_ba),
    }


def summarize(report: Dict[str, object]) -> Dict[str, Dict[str, int]]:
    def count(items):
        c = {"EQUIVALENTE": 0, "ALTERADO": 0, "SEM_CORRESPONDENCIA": 0}
        for it in items:
            c[it["best_match"]["label"]] += 1
        return c

    return {
        "A→B": count(report["a_to_b"]),
        "B→A": count(report["b_to_a"]),
    }


def chunk_message(summary: Dict[str, Dict[str, int]]) -> str:
    totals = {"EQUIVALENTE": 0, "ALTERADO": 0, "SEM_CORRESPONDENCIA": 0}
    for direction in summary.values():
        for k, v in direction.items():
            totals[k] += v

    if totals["ALTERADO"] == 0 and totals["SEM_CORRESPONDENCIA"] == 0:
        return (
            "Os documentos apresentam conteúdo praticamente idêntico nos trechos analisados. "
            "Não foram encontradas diferenças relevantes por chunks."
        )

    return (
        "Foram identificadas diferenças relevantes entre os documentos ao comparar trechos (chunks). "
        "A explicação abaixo foi gerada com base somente nos trechos divergentes."
    )


# -----------------------------
# Evidências + LLM (Abordagem 3)
# -----------------------------
def _clip(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def build_evidences(report: Dict[str, object]) -> Dict[str, List[Dict[str, object]]]:
    """
    Seleciona evidências para a LLM:
    - pega apenas itens com label != EQUIVALENTE
    - ordena por menor score (mais diferente primeiro)
    - limita quantidade
    """
    def pick(items: List[Dict[str, object]], limit: int) -> List[Dict[str, object]]:
        diffs = [it for it in items if it["best_match"]["label"] != "EQUIVALENTE"]
        diffs.sort(key=lambda x: x["best_match"]["score"])  # mais diferente primeiro
        diffs = diffs[:limit]
        out = []
        for it in diffs:
            out.append(
                {
                    "direction": it["direction"],
                    "score": round(float(it["best_match"]["score"]), 4),
                    "label": it["best_match"]["label"],
                    "src_text": _clip(it["src_text"], MAX_TEXT_CHARS_PER_EVIDENCE),
                    "best_dst_text": _clip(it["best_dst_text"], MAX_TEXT_CHARS_PER_EVIDENCE),
                }
            )
        return out

    return {
        "A→B": pick(report["a_to_b"], MAX_EVIDENCES_PER_DIRECTION),
        "B→A": pick(report["b_to_a"], MAX_EVIDENCES_PER_DIRECTION),
    }


def build_prompt(pdf_a: str, pdf_b: str, summary: Dict[str, Dict[str, int]], evidences: Dict[str, List[Dict[str, object]]]) -> str:
    return f"""
Você é um analista de documentos. Sua tarefa é explicar DIFERENÇAS entre dois documentos com base SOMENTE nas evidências fornecidas.

Regras:
- Use apenas as evidências (trechos). NÃO invente campos, valores, datas ou CNPJs que não estejam nos trechos.
- Se as evidências forem insuficientes para afirmar algo, diga "não foi possível confirmar pelos trechos fornecidos".
- Foque em notas fiscais/recibos: diferenças de valor, data, itens, identificadores (nº/serie/chave), emitente/destinatário quando aparecerem nos trechos.

Entrada:
PDF_A = {pdf_a}
PDF_B = {pdf_b}

Resumo (chunks):
{json.dumps(summary, ensure_ascii=False, indent=2)}

Evidências (apenas trechos divergentes):
{json.dumps(evidences, ensure_ascii=False, indent=2)}

Saída:
- Gere um JSON com as chaves:
  - "conclusion": string curta (ex: "Diferentes", "Muito parecidos", "Inconclusivo")
  - "high_level": 2 a 4 frases explicando o resultado
  - "key_differences": lista de objetos com:
      - "what_changed": string
      - "evidence": string curta citando o trecho (sem inventar)
      - "direction": "A→B" ou "B→A"
  - "limits": lista de limitações (ex: "PDF pode ter template semelhante", "Trechos insuficientes para confirmar valor total", etc.)
Retorne APENAS o JSON (sem markdown).
""".strip()


def explain_with_llm(pdf_a: Path, pdf_b: Path, report: Dict[str, object]) -> Dict[str, object]:
    settings = load_settings()
    llm = build_llm(settings)

    summary = summarize(report)
    evidences = build_evidences(report)

    prompt = build_prompt(str(pdf_a), str(pdf_b), summary, evidences)

    # invoke retorna AIMessage; .content é string
    response = llm.invoke(prompt)
    content = getattr(response, "content", "") or ""

    # tenta parsear JSON; se falhar, devolve texto bruto
    try:
        parsed = json.loads(content)
        return {"ok": True, "parsed": parsed, "raw": content}
    except Exception:
        return {"ok": False, "parsed": None, "raw": content}


def build_result(pdf_a: Path, pdf_b: Path, report: Dict[str, object]) -> Dict[str, object]:
    summary = summarize(report)
    msg = chunk_message(summary)

    llm_expl = explain_with_llm(pdf_a, pdf_b, report)

    return {
        "approach": "CHUNK_SIMILARITY_LLM",
        "summary": summary,
        "message": msg,
        "evidences_used": build_evidences(report),
        "llm": {
            "ok": llm_expl["ok"],
            "explanation": llm_expl["parsed"],
            "raw": llm_expl["raw"],
        },
        "meta": report["meta"],
    }


# -----------------------------
# CLI
# -----------------------------
def parse_args() -> Tuple[Path, Path, int, str, bool]:
    import argparse

    p = argparse.ArgumentParser(description="Abordagem 3 — Similaridade por chunks + LLM (explicável)")
    p.add_argument("--a", required=True, help="PDF A")
    p.add_argument("--b", required=True, help="PDF B")
    p.add_argument("--top-k", type=int, default=TOP_K_DEFAULT, help="Top-K matches por chunk (default: 3)")
    p.add_argument("--out", default="", help="Salvar resultado final em JSON (inclui explicação)")
    p.add_argument("--json", action="store_true", help="Imprime resultado em JSON")
    args = p.parse_args()

    return Path(args.a), Path(args.b), int(args.top_k), str(args.out), bool(args.json)


if __name__ == "__main__":
    pdf_a, pdf_b, top_k, out_path, as_json = parse_args()

    # 1) Abordagem 2 (chunks) -> report
    report = compare_by_chunks(pdf_a, pdf_b, top_k=top_k)

    # 2) Abordagem 3 -> explanation
    result = build_result(pdf_a, pdf_b, report)

    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("== RESUMO ==")
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
        print(f"\nMESSAGE={result['message']}")
        print("\n== LLM ==")
        if result["llm"]["ok"]:
            print(json.dumps(result["llm"]["explanation"], ensure_ascii=False, indent=2))
        else:
            print("Falha ao parsear JSON da LLM. Conteúdo bruto:")
            print(result["llm"]["raw"])

    if out_path:
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nResultado salvo em: {out_path}")
