# src/compare_chunks.py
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
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

Provider = Literal["openai", "gemini"]

# -----------------------------
# Constantes (tuning)
# -----------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

TOP_K_DEFAULT = 3

# Thresholds iniciais para NF/recibo (ajuste com seu dataset)
THRESHOLD_EQUIVALENTE = 0.85
THRESHOLD_ALTERADO = 0.65


# -----------------------------
# Settings / Environment
# -----------------------------
@dataclass(frozen=True)
class Settings:
    provider: Provider
    api_key: str
    embedding_model: str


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
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY não definido")
        if not model:
            raise RuntimeError("OPENAI_EMBEDDING_MODEL não definido")
        return Settings(provider="openai", api_key=api_key, embedding_model=model)

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    model = os.getenv("GOOGLE_EMBEDDING_MODEL", "").strip()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY não definido")
    if not model:
        raise RuntimeError("GOOGLE_EMBEDDING_MODEL não definido")
    return Settings(provider="gemini", api_key=api_key, embedding_model=model)


def build_embeddings(settings: Settings):
    if settings.provider == "openai":
        os.environ["OPENAI_API_KEY"] = settings.api_key
        return OpenAIEmbeddings(model=settings.embedding_model)

    os.environ["GOOGLE_API_KEY"] = settings.api_key
    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)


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
# Embeddings / Similaridade por chunks
# -----------------------------
def _embed(emb, chunks: List[str]) -> np.ndarray:
    vectors = emb.embed_documents(chunks)
    return np.array(vectors, dtype=np.float32)


def _normalize_rows(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def _top_k_matches(va: np.ndarray, vb: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Para cada vetor em A, encontra os top-k vetores mais similares em B (cosine).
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


# -----------------------------
# Core (Abordagem 2)
# -----------------------------
def compare_by_chunks(pdf_a: Path, pdf_b: Path, top_k: int = TOP_K_DEFAULT) -> Dict[str, object]:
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

    report = {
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

    return report


# -----------------------------
# Summary + Message (produto)
# -----------------------------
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
    """
    Mensagem “tipo produto” baseada no resumo.

    Regra simples:
      - Se houver qualquer ALTERADO ou SEM_CORRESPONDENCIA em qualquer direção: documentos diferem em conteúdo.
      - Caso contrário: conteúdo muito semelhante.
    """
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
        "O relatório detalhado indica quais partes são equivalentes, alteradas ou sem correspondência."
    )


def build_result(report: Dict[str, object]) -> Dict[str, object]:
    summary = summarize(report)
    return {
        "approach": "CHUNK_SIMILARITY",
        "summary": summary,
        "message": chunk_message(summary),
        "meta": report["meta"],
    }


# -----------------------------
# CLI
# -----------------------------
def parse_args() -> Tuple[Path, Path, int, str, bool]:
    import argparse

    p = argparse.ArgumentParser(description="Abordagem 2 — Similaridade por chunks (diff semântico)")
    p.add_argument("--a", required=True, help="PDF A")
    p.add_argument("--b", required=True, help="PDF B")
    p.add_argument("--top-k", type=int, default=TOP_K_DEFAULT, help="Top-K matches por chunk (default: 3)")
    p.add_argument("--out", default="", help="Salvar relatório detalhado em JSON")
    p.add_argument("--json", action="store_true", help="Imprime resultado (summary+message) em JSON")
    args = p.parse_args()

    return Path(args.a), Path(args.b), int(args.top_k), str(args.out), bool(args.json)


if __name__ == "__main__":
    pdf_a, pdf_b, top_k, out_path, as_json = parse_args()

    report = compare_by_chunks(pdf_a, pdf_b, top_k=top_k)
    result = build_result(report)

    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("== RESUMO ==")
        print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
        print(f"\nMESSAGE={result['message']}")

    if out_path:
        Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nRelatório salvo em: {out_path}")
