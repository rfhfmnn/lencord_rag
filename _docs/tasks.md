# Backlog de Tareas — `lencord_rag`

> Cada tarea está diseñada para completarse en una sola sesión y ser lo suficientemente autocontenida como para asignarse de forma independiente (usando [`_docs/SPEC.md`](SPEC.md) como referencia de arquitectura).

---

## 1. Configurar proyecto Python vacío con `uv` y una prueba que pase
Objetivo: Inicializar la estructura base del paquete `lencord_rag` con `uv`, `ruff` y `pytest` verificando que el entorno ejecute al menos un test en verde.
Descripción: Crear `pyproject.toml` (Python 3.11+, layout `src/lencord_rag/`, `pytest` y `ruff`), `.gitignore` (excluyendo `.env`, `data/index/` y cachés) y `.env.example` con las variables documentadas en `_docs/SPEC.md`. Agregar el paquete vacío `src/lencord_rag/__init__.py` y una prueba inicial en `tests/test_smoke.py` que importe el paquete y verifique su versión. La tarea queda lista cuando `uv sync`, `uv run ruff check .` y `uv run pytest` pasan sin errores.

## 2. Organizar el corpus inicial de 28 PDFs en `data/raw/`
Objetivo: Clasificar y mover los 28 PDFs actuales de la raíz a una estructura limpia bajo `data/raw/`.
Descripción: Crear las carpetas `data/raw/regulation/` (leyes argentinas, `CCyCN.pdf`, `RG 717-17.pdf` y comunicaciones BCRA `A*.pdf`) y `data/raw/papers/` (papers académicos, libros e informes fintech/crowdlending) y mover allí los 28 archivos sin modificar su contenido. Documentar en un pequeño inventario o test de estructura que los 28 archivos siguen íntegros y que la raíz del repositorio quedó libre de PDFs sueltos.

## 3. Definir configuración (`config.py`) y modelos de dominio Pydantic v2 (`models.py`)
Objetivo: Establecer los contratos de datos tipados y la configuración centralizada que compartirán todos los módulos del pipeline RAG.
Descripción: Implementar `Settings` en `src/lencord_rag/config.py` usando `pydantic-settings` (API key de Gemini, modelos, rutas de `data/raw` y `data/index`, `embedding_dim=768` y parámetros de retrieval). Definir en `src/lencord_rag/models.py` los modelos Pydantic v2 (`PageContent`, `DocumentMetadata`, `Chunk`, `ScoredChunk`, `RetrievalTrace`, `VerifiedCitation` y `RAGResponse`) según `_docs/SPEC.md`, junto con tests unitarios en `tests/test_models.py` que validen defaults y serialización.

## 4. Implementar parser de PDFs con `PyMuPDF` y detector de páginas sin texto
Objetivo: Extraer texto limpio página por página de cualquier PDF del corpus reportando posibles páginas escaneadas o vacías.
Descripción: Crear `src/lencord_rag/ingestion/loader.py` usando `pymupdf` (`fitz`) para devolver una lista de `PageContent` con número de página (1-indexed), limpieza básica de guiones/espacios, inferencia de `doc_type` por carpeta y detección simple de idioma (`es`/`en`). Incluir un chequeo de calidad que marque páginas con menos de 30 caracteres útiles y escribir tests unitarios en `tests/test_loader.py` usando PDFs sintéticos generados en `tmp_path`.

## 5. Implementar chunker baseline recursivo (`RecursiveChunker`)
Objetivo: Contar con una estrategia de chunking genérica y determinística que sirva tanto para el MVP inicial como de línea base en evaluación.
Descripción: Definir el `Protocol` `BaseChunker` e implementar `RecursiveChunker` en `src/lencord_rag/ingestion/chunkers.py`, dividiendo texto por párrafos y oraciones con tamaño máximo y overlap configurables, propagando `page_start`/`page_end` y generando `chunk_id` determinísticos. Escribir tests unitarios en `tests/test_chunkers.py` que comprueben límites de tamaño, solapamiento, preservación de páginas y reproducibilidad de IDs.

## 6. Implementar `EmbeddingProvider` Protocol y proveedor Gemini (`gemini-embedding-001`)
Objetivo: Convertir chunks y consultas en vectores multilingües ES/EN mediante una interfaz desacoplada y tolerante a fallos de red.
Descripción: Definir `EmbeddingProvider` (`Protocol` con `embed_documents` y `embed_query`) en `src/lencord_rag/embeddings/base.py` e implementar `GeminiEmbeddingProvider` en `src/lencord_rag/embeddings/gemini.py` con `google-genai`, batching, `task_type` diferenciado (`RETRIEVAL_DOCUMENT` vs. `RETRIEVAL_QUERY`), `output_dimensionality` configurable y retries con `tenacity`. Cubrir batching, retries y paso correcto de `task_type` con tests unitarios mockeados en `tests/test_embeddings.py`.

## 7. Implementar almacén vectorial local con Qdrant (`QdrantVectorStore`)
Objetivo: Persistir y consultar embeddings con filtrado por metadata en disco local sin requerir Docker.
Descripción: Crear `src/lencord_rag/retrieval/vector_store.py` envolviendo `QdrantClient(path=...)` con colección de distancia `Cosine` y soporte para `upsert_chunks`, `delete_by_doc_id` y `search(vector, top_k, filters)` filtrando por `doc_type`, `language` o `filename`. Escribir tests de integración rápidos en `tests/test_vector_store.py` usando `tmp_path` para validar inserción, búsqueda por similitud, filtros y borrado por documento.

## 8. Implementar pipeline de ingesta incremental y comando CLI `ingest`
Objetivo: Indexar los PDFs de `data/raw/` de forma idempotente e incremental desde la línea de comandos.
Descripción: Crear `src/lencord_rag/ingestion/pipeline.py` combinando loader, chunker, embeddings y Qdrant, manteniendo un `data/index/manifest.json` con el `sha256` de cada PDF y la configuración de ingesta para saltar archivos sin cambios o re-indexar con `--force`. Exponer el comando `uv run lencord-rag ingest` en `src/lencord_rag/cli.py` con barras de progreso en `rich` y añadir tests en `tests/test_ingestion_pipeline.py` con embeddings mockeados.

## 9. Implementar prompts de grounding y generador estructurado con Gemini
Objetivo: Generar respuestas en español basadas exclusivamente en los chunks etiquetados `[C1]..[Ck]` usando Structured Outputs de Pydantic v2.
Descripción: Crear `src/lencord_rag/generation/prompts.py` con system/user prompts que exijan citas inline, extractos literales y abstención explícita ante falta de evidencia, y `src/lencord_rag/generation/generator.py` usando `google-genai` (`gemini-2.5-flash`) con retries (`tenacity`) y registro de tokens y costo estimado. Escribir tests unitarios con cliente mockeado en `tests/test_generator.py` verificando el parseo del schema `RawLLMResponse` y el cálculo de uso/costos.

## 10. Implementar verificador determinístico de citas y regla de abstención
Objetivo: Garantizar por código que ninguna respuesta cite archivos, páginas o fragmentos inexistentes en los chunks recuperados.
Descripción: Implementar `src/lencord_rag/generation/verifier.py` para validar cada `chunk_id` devuelto por el LLM contra el conjunto recuperado, completar la metadata autoritativa (`filename`, `page_start`/`page_end`, `section`, `article`) desde el objeto `Chunk` real y comprobar que el `quote` exista dentro del texto del chunk (match exacto o normalizado). Si el LLM reporta `insufficient_evidence` o no queda ninguna cita verificada, forzar el estado de abstención y cubrir todos los casos límite en `tests/test_verifier.py`.

## 11. Implementar comando CLI `ask` (MVP Vector-Only End-to-End)
Objetivo: Poder hacer preguntas desde la terminal sobre el corpus indexado y ver respuestas con citas verificadas y modo `--debug`.
Descripción: Integrar `QdrantVectorStore`, `Generator` y `CitationVerifier` en un servicio de consulta y exponer `uv run lencord-rag ask "<pregunta>"` en `src/lencord_rag/cli.py` con formato legible en `rich`. Incluir los flags `--debug` (imprime los chunks recuperados, sus scores, latencias y costo/tokens), `--top-k`, `--doc-type` y `--lang`, además de tests de CLI con `typer.testing.CliRunner` en `tests/test_cli.py`.

## 12. Implementar chunker legal para normativa argentina (`LegalChunker`)
Objetivo: Preservar la estructura jurídica de leyes, `CCyCN`, `RG 717-17` y comunicaciones BCRA sin partir artículos arbitrariamente.
Descripción: Añadir `LegalChunker` en `src/lencord_rag/ingestion/chunkers.py` detectando encabezados de `TÍTULO`, `CAPÍTULO`, `ARTÍCULO N°`/`Art. N°` y secciones de comunicaciones BCRA para mantener artículos íntegros cuando caben en el límite y sub-dividir con overlap los artículos extensos propagando `section` y `article` a todos los sub-chunks. Escribir tests en `tests/test_legal_chunker.py` sobre fragmentos reales de normativa argentina validando la extracción de artículos y metadata.

## 13. Implementar chunker académico para papers y libros (`AcademicChunker`)
Objetivo: Segmentar papers e informes respetando jerarquías de secciones, párrafos y el filtrado opcional de bibliografía.
Descripción: Añadir `AcademicChunker` en `src/lencord_rag/ingestion/chunkers.py` apoyado en encabezados extraídos con `pymupdf4llm` para propagar `section`, conservar el rango de páginas y detectar/etiquetar bloques de `References`/`Bibliografía` para excluirlos opcionalmente del índice. Integrar un dispatcher por `doc_type` (`--chunker domain|baseline` en `ingest`) y cubrir el comportamiento con tests unitarios en `tests/test_academic_chunker.py`.

## 14. Implementar índice BM25 persistido con tokenizador ES/EN (`BM25Store`)
Objetivo: Habilitar búsqueda léxica exacta sobre siglas, números de ley, artículos y términos técnicos del corpus.
Descripción: Crear `src/lencord_rag/retrieval/bm25_store.py` con un tokenizador bilingüe ES/EN (minúsculas, normalización de acentos y preservación de códigos como `27.349`, `717-17`, `A6885`, `P2P`) sobre `rank-bm25`, persistiendo el índice y los chunks en `data/index/` con soporte de filtros por metadata. Integrar su actualización en el pipeline de ingesta incremental y verificar en `tests/test_bm25_store.py` que consultas exactas como `"RG 717-17"` o `"Artículo 22"` rankeen primero el chunk esperado.

## 15. Implementar Reciprocal Rank Fusion (RRF) y `HybridRetriever` con `RetrievalTrace`
Objetivo: Combinar búsqueda vectorial y BM25 de forma transparente registrando los rankings y scores de cada señal.
Descripción: Implementar `reciprocal_rank_fusion` en `src/lencord_rag/retrieval/fusion.py` ($\sum \frac{1}{k + \text{rank}_i}$) y el orquestador `HybridRetriever` en `src/lencord_rag/retrieval/retriever.py` soportando `--mode vector|bm25|hybrid` y devolviendo un `RetrievalTrace` completo (vector rank/score, BM25 rank/score, RRF score y latencias). Actualizar el comando `ask --debug` para mostrar la tabla comparativa de rankings y cubrir la fusión y los modos con tests en `tests/test_hybrid_retrieval.py`.

## 16. Implementar `Reranker` Protocol, `FlashRankReranker` y `GeminiReranker`
Objetivo: Reordenar los top-20 candidatos del retrieval con un Cross-Encoder local en CPU y permitir compararlo contra `none` y `gemini`.
Descripción: Crear `src/lencord_rag/retrieval/reranker.py` con el `Protocol` `Reranker` y tres implementaciones intercambiables: `FlashRankReranker` (modelo multilingüe ONNX en CPU), `NoOpReranker` (`none`) y `GeminiReranker` (opcional con structured output). Conectarlo al final de `HybridRetriever`, registrar `rerank_score` y latencia en `RetrievalTrace`, exponer `--reranker flashrank|gemini|none` en `ask`, y agregar tests unitarios mockeados en `tests/test_reranker.py`.

## 17. Curar el Golden Dataset de evaluación (`data/eval/golden_dataset.json`)
Objetivo: Construir un benchmark representativo y validado por schema para medir objetivamente mejoras en retrieval y generación.
Descripción: Definir los modelos Pydantic `EvalCase` y `EvalDataset` y crear `data/eval/golden_dataset.json` con 20 a 30 preguntas reales basadas en los PDFs del corpus (normativa exacta en ES, preguntas en ES sobre papers en EN, síntesis multi-pasaje y 3–5 preguntas "trampa" con `should_abstain=True`). Agregar un test en `tests/test_eval_dataset.py` que valide el archivo contra el schema y verifique que todos los archivos esperados existan en `data/raw/`.

## 18. Implementar métricas determinísticas de retrieval y diagnóstico de causa raíz
Objetivo: Medir calidad de retrieval y validez de citas a costo \$0 y clasificar automáticamente si un fallo pertenece al retrieval o al generador.
Descripción: Crear `src/lencord_rag/evaluation/metrics.py` implementando `Hit Rate@k`, `Recall@k`, `MRR` (pre y post reranking), `Citation Validity Rate` y `Abstention Accuracy`. Añadir la función de clasificación de causa raíz (`OK`, `RETRIEVAL_FAILURE`, `GENERATION_FAILURE`, `ABSTENTION_ERROR`) según la matriz 2×2 definida en `_docs/SPEC.md` y cubrir todas las fórmulas y casos borde con tests unitarios en `tests/test_metrics.py`.

## 19. Implementar LLM-as-a-Judge y runner comparativo de experimentos (`eval run` / `eval compare`)
Objetivo: Ejecutar experimentos reproducibles sobre el Golden Dataset y comparar configuraciones (`vector_only`, `bm25_only`, `hybrid_rrf`, `hybrid_rrf_rerank`).
Descripción: Implementar `src/lencord_rag/evaluation/judge.py` con Gemini + Pydantic v2 para puntuar `Faithfulness` (1–5) y `Answer Relevance` (1–5) con justificación breve, y `src/lencord_rag/evaluation/runner.py` para guardar reportes versionados en `data/eval/reports/` sin sobrescribir corridas previas. Exponer los comandos CLI `eval run --name <exp>` y `eval compare <exp1> <exp2>` y validar la lógica con tests mockeados en `tests/test_eval_runner.py`.

## 20. Construir la UI web liviana en Streamlit con inspector de retrieval y citas
Objetivo: Ofrecer una interfaz visual para consultar el corpus, inspeccionar citas verificadas y debuggear scores en vivo sin acoplar el core RAG.
Descripción: Implementar `src/lencord_rag/ui/app.py` consumiendo el core de `lencord_rag` con un panel principal (pregunta, respuesta, badge de estado `Verificado`/`Parcial`/`Abstención` y citas expandibles con archivo, página, artículo y fragmento) y una barra lateral para ajustar en vivo modo, reranker, `top_k` y filtros. Incluir una pestaña de Inspector de Retrieval que muestre la tabla de `RetrievalTrace` (`Vector`, `BM25`, `RRF`, `Rerank`, latencias y tokens/costo) y verificar su arranque con `uv run streamlit run src/lencord_rag/ui/app.py`.

---

## 21. (Opcional) Implementar `SentenceTransformersProvider` local para comparar embeddings
Objetivo: Probar la extensibilidad de `EmbeddingProvider` comparando embeddings locales contra `gemini-embedding-001` en el harness de evaluación.
Descripción: Crear `src/lencord_rag/embeddings/local.py` implementando el `Protocol` `EmbeddingProvider` con un modelo multilingüe local (como `BAAI/bge-m3` o `intfloat/multilingual-e5-base`) detrás de un extra opcional en `pyproject.toml`. Añadir soporte por configuración/flag para indexar y correr una evaluación comparativa en `data/eval/reports/` documentando el tradeoff entre latencia/RAM local y calidad de Recall@k.

## 22. (Opcional) Agregar chat multi-turno con *Query Rewriting* en Streamlit
Objetivo: Permitir preguntas de seguimiento conversacionales sin degradar la precisión del retrieval stateless.
Descripción: Implementar un módulo opcional de *query rewriting* que, dado el historial reciente y la nueva pregunta, genere una consulta autocontenida mediante Gemini antes de invocar al `HybridRetriever`. Mostrar en el Inspector de Retrieval tanto la pregunta original como la consulta reescrita para mantener la trazabilidad completa, junto con tests unitarios mockeados.

## 23. (Opcional) Agregar comando CLI `inspect` para previsualizar chunks de un PDF
Objetivo: Depurar visualmente cómo el loader y los chunkers segmentan un archivo específico antes de indexarlo.
Descripción: Añadir el comando `uv run lencord-rag inspect <ruta_pdf> --chunker baseline|legal|academic` en `src/lencord_rag/cli.py` que imprima con `rich` estadísticas de páginas (incluidas alertas de páginas sin texto), cantidad de chunks, distribución de longitudes y una muestra de chunks con su metadata (`page`, `section`, `article`). Cubrir el comando con un test usando `CliRunner` y un PDF sintético en `tests/test_cli.py`.
