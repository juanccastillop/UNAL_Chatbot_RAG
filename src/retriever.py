import json
import os
from typing import List, Dict, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils import build_history_aware_query


class Retriever:
    """
    Retriever semántico basado en FAISS + SentenceTransformers.

    Responsabilidades:
    - cargar índice FAISS
    - cargar chunks con metadatos
    - generar embeddings de consulta
    - recuperar top-k fragmentos relevantes
    - enriquecer búsquedas con historial conversacional
    """

    def __init__(
        self,
        index_path: str = "storage/index.faiss",
        docs_path: str = "storage/docs.json",
        embedding_model_name: str = "intfloat/multilingual-e5-base",
        use_e5_format: bool = True
    ):
        self.index_path = index_path
        self.docs_path = docs_path
        self.embedding_model_name = embedding_model_name
        self.use_e5_format = use_e5_format

        self.index = None
        self.docs: List[Dict[str, Any]] = []
        self.embed_model = None

        self._load_resources()

    def _load_resources(self) -> None:
        """
        Carga:
        - índice FAISS
        - docs.json
        - modelo de embeddings
        """
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"No se encontró el índice FAISS en: {self.index_path}")

        if not os.path.exists(self.docs_path):
            raise FileNotFoundError(f"No se encontró docs.json en: {self.docs_path}")

        # 1. Cargar índice FAISS
        self.index = faiss.read_index(self.index_path)

        # 2. Cargar docs
        with open(self.docs_path, "r", encoding="utf-8") as f:
            self.docs = json.load(f)

        if not isinstance(self.docs, list):
            raise ValueError("docs.json debe contener una lista de chunks.")

        if len(self.docs) == 0:
            raise ValueError("docs.json está vacío.")

        # 3. Cargar modelo de embeddings
        self.embed_model = SentenceTransformer(self.embedding_model_name)

    def _prepare_query(self, question: str, history_text: str = "") -> str:
        """
        Construye la consulta final para embeddings.
        """
        query = build_history_aware_query(question, history_text)

        if self.use_e5_format:
            query = f"query: {query}"

        return query.strip()

    def _embed_query(self, question: str, history_text: str = "") -> np.ndarray:
        """
        Genera embedding normalizado para la consulta.
        """
        prepared_query = self._prepare_query(question, history_text)

        embedding = self.embed_model.encode(
            [prepared_query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return np.array(embedding).astype("float32")

    def search(
        self,
        question: str,
        k: int = 5,
        history_text: str = ""
    ) -> List[Dict[str, Any]]:
        """
        Busca los top-k chunks más relevantes para una pregunta.
        """
        if not question or not question.strip():
            return []

        if k <= 0:
            return []

        if self.index is None or not self.docs:
            return []

        k = min(k, len(self.docs))

        query_embedding = self._embed_query(question, history_text)
        distances, indices = self.index.search(query_embedding, k)

        results = []

        for rank, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(self.docs):
                continue

            doc = self.docs[idx]
            text = doc.get("text", "").strip()

            if not text:
                continue

            result = {
                "text": text,
                "source": doc.get("source", "desconocido"),
                "page": doc.get("page", "?"),
                "total_pages": doc.get("total_pages", "?"),
                "chunk_id": doc.get("chunk_id", idx),
                "chunk_index_in_page": doc.get("chunk_index_in_page", 0),
                "length": len(text),
                "score": float(distances[0][rank]),  # menor = más similar si usas L2
                "rank": rank + 1
            }

            results.append(result)

        return results

    def build_context(
        self,
        chunks: List[Dict[str, Any]],
        max_chunks: int = 3,
        min_text_length: int = 120,
        max_per_source_page: int = 1
    ) -> List[Dict[str, Any]]:
        """
        Selecciona los chunks que realmente se usarán en el prompt.

        Estrategia mejorada:
        - ordena por score ascendente (mejor primero)
        - descarta chunks vacíos o demasiado cortos
        - elimina duplicados exactos
        - limita repeticiones de la misma fuente/página
        - toma máximo max_chunks

        :param chunks: resultados recuperados
        :param max_chunks: máximo de chunks a usar
        :param min_text_length: longitud mínima aceptable de chunk
        :param max_per_source_page: máximo chunks por misma fuente/página
        :return: lista filtrada
        """
        if not chunks:
            return []

        # 1. Ordenar por score ascendente (mejor primero)
        sorted_chunks = sorted(chunks, key=lambda c: c.get("score", float("inf")))

        filtered = []
        seen_texts = set()
        source_page_counter = {}

        for chunk in sorted_chunks:
            text = chunk.get("text", "").strip()
            source = chunk.get("source", "desconocido")
            page = chunk.get("page", "?")
            key_source_page = (source, page)

            # 2. Descartar vacíos o demasiado cortos
            if not text:
                continue

            if len(text) < min_text_length:
                continue

            # 3. Eliminar duplicados exactos
            if text in seen_texts:
                continue

            # 4. Limitar repetición de misma fuente/página
            count_same_page = source_page_counter.get(key_source_page, 0)
            if count_same_page >= max_per_source_page:
                continue

            seen_texts.add(text)
            source_page_counter[key_source_page] = count_same_page + 1
            filtered.append(chunk)

            if len(filtered) >= max_chunks:
                break

        return filtered

    def has_relevant_context(
        self,
        chunks: List[Dict[str, Any]],
        min_results: int = 1,
        min_text_length: int = 80
    ) -> bool:
        """
        Determina si hay suficiente contexto recuperado para intentar responder.

        :param chunks: lista de resultados
        :param min_results: mínimo requerido
        :param min_text_length: longitud mínima por chunk
        :return: True/False
        """
        if not chunks:
            return False

        valid_chunks = [
            c for c in chunks
            if c.get("text", "").strip() and len(c.get("text", "").strip()) >= min_text_length
        ]

        return len(valid_chunks) >= min_results

    def get_stats(self) -> Dict[str, Any]:
        """
        Devuelve estadísticas útiles del retriever.
        """
        return {
            "index_path": self.index_path,
            "docs_path": self.docs_path,
            "embedding_model_name": self.embedding_model_name,
            "num_docs": len(self.docs),
            "index_dimension": self.index.d if self.index is not None else None,
            "use_e5_format": self.use_e5_format
        }