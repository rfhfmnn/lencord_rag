# SPEC — `lencord_rag` (RAG Q&A sobre Crowdlending y Normativa P2P)

> **Propósito:** Especificación técnica y de aprendizaje para el **Paso 4 (Retrieval, Embeddings, and RAG)** del camino hacia AI Engineer.  
> **Principio rector:** Máxima claridad arquitectónica y trazabilidad (*glass-box RAG*). Evitamos frameworks "caja negra" (LangChain/LlamaIndex) para implementar, entender y medir cada pieza del pipeline.

---

## 1. Objetivo y Alcance

Construir una aplicación de **Question Answering (RAG)** estrictamente fundamentada sobre la base documental de un proyecto de **crowdlending / préstamos P2P**.

### Corpus inicial
- **28 archivos PDF (~40 MB)**, diseñado para crecer incrementalmente sin re-ingestar todo desde cero.
- **Bilingüe (Español + Inglés):**
  - **Normativa y regulación argentina (ES):** `CCyCN.pdf` (Código Civil y Comercial de la Nación), Leyes (`21.526`, `25.326`, `25.506`, `27.349`, `27.444`), CNV (`RG 717-17.pdf`) y Comunicaciones BCRA (`A6885`, `A7146`, `A7363`, `A7621`, `A7719`).
  - **Papers académicos, informes y libros (ES/EN):** estudios de ecosistema fintech/crowdfunding en LATAM y papers/libros internacionales en inglés sobre riesgo crediticio P2P, inclusión financiera, factores de éxito y blockchain.

### Requisitos clave
1. **Fundamentación estricta:** toda respuesta debe basarse exclusivamente en los pasajes recuperados del corpus. Si no hay evidencia suficiente, el sistema **se abstiene** explícitamente.
2. **Citas verificables por código:** cada afirmación cita el **archivo**, **página**, **sección/artículo** y **fragmento exacto**, resueltos y validados determinísticamente contra el almacén de chunks (nunca confiando ciegamente en que el LLM copie metadata).
3. **Inspeccionabilidad y debugging:** en cada consulta debe ser posible ver los candidatos de Vector Search, BM25, fusión RRF y Reranking con sus scores y rankings, para distinguir objetivamente fallos de *retrieval* vs. fallos de *generación*.
4. **Evaluación cuantitativa:** comparar configuraciones (`vector_only` vs. `bm25_only` vs. `hybrid_rrf` vs. `hybrid_rrf_rerank`, y chunking baseline vs. adaptado por dominio) sobre un Golden Dataset propio.

### Fuera de alcance en v1 (posibles extensiones futuras)
- Chat multi-turno con *query rewriting* (marcado como mejora opcional al final del backlog).
- OCR pesado con modelos de visión (`Docling` / `Tesseract`) — en v1 detectamos y reportamos páginas sin texto extraíble para visibilidad.
- Despliegue multi-usuario en la nube / autenticación.

---

## 2. Decisiones Técnicas y Tradeoffs

| Dimensión | Decisión elegida | Por qué (y qué aprendés) | Alternativa descartada / Tradeoff |
| :--- | :--- | :--- | :--- |
| **Core RAG** | Python puro + `Protocol`s (sin LangChain) | Control total sobre prompts, scores, RRF, citas y errores. Cero abstracciones ocultas. | LangChain/LlamaIndex: más rápido para un demo, peor para entender y debuggear RAG real. |
| **Interfaz** | Core desacoplado + **CLI (`typer` + `rich`)** + **Streamlit** | CLI rápida para ingesta, debug y evaluación; Streamlit para chatear viendo chunks/scores al costado. | FastAPI + React: mucho boilerplate HTTP/frontend fuera del foco del Paso 4. |
| **LLM** | Gemini (`gemini-2.5-flash`) vía `google-genai` | Reutiliza tu stack del Paso 3 (structured outputs Pydantic v2, retries, tracking de tokens/costos). Excelente ES/EN. | Ollama local: más lento en CPU y menor fidelidad en structured outputs estrictos. |
| **Embeddings** | `gemini-embedding-001` detrás de un `EmbeddingProvider` `Protocol` | Excelente multilingüe ES↔EN, soporta `task_type` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) y reducción Matryoshka (ej. 768 dims). Sin PyTorch local. | `sentence-transformers` local: offline/gratis pero lento en CPU para re-indexar `CCyCN.pdf` + 27 PDFs. El `Protocol` permite enchufarlo luego para comparar. |
| **Vector DB** | **Qdrant local en disco** (`QdrantClient(path=...)`) | Vector DB de producción con filtros ricos de metadata, sin necesidad de Docker. Migrar a servidor/cloud es cambiar 1 línea. | ChromaDB (filtros menos robustos); Qdrant Docker (fricción de infraestructura en Windows). |
| **Búsqueda Híbrida** | **BM25 (`rank-bm25`)** separado + **RRF** implementado a mano | Transparencia total: podés inspeccionar score vectorial, score BM25 y score RRF por separado. Ideal para artículos legales y siglas exactas (`RG 717-17`, `LTV`). | Híbrido opaco dentro de un motor: oculta cómo funciona RRF y dificulta debuggear cada señal. |
| **Reranking** | **FlashRank** (Cross-Encoder multilingüe en ONNX) detrás de un `Reranker` `Protocol` + modos `none` y `gemini` | Aprende *bi-encoder* vs. *cross-encoder* en CPU sin instalar PyTorch ni API keys extra. Permite A/B testing trivial en evaluación. | Cohere Rerank (segunda API key/cuota); solo LLM reranker (más lento y caro). |
| **Parsing PDF** | **PyMuPDF** (`pymupdf` + `pymupdf4llm`) + detector de páginas sin texto | Muy rápido en Windows, conserva número de página exacto y estructura Markdown. | Docling: mejor en tablas complejas/OCR pero muy pesado (PyTorch) y lento en CPU. |
| **Chunking** | Baseline recursivo → luego **2 estrategias adaptadas** (legal por artículos y académico por secciones) | Enseña en la práctica por qué la estrategia de chunking según tipo de documento mueve drásticamente el Recall@k. | Un solo chunker fijo: parte artículos legales y mezcla secciones académicas. |
| **Evaluación** | **Harness propio** (Golden Dataset + `Recall@k`/`MRR` + LLM-as-a-Judge con Pydantic v2) | Cero magia negra; separa métricas determinísticas de retrieval (\$0) de métricas de generación, y clasifica causa raíz. | RAGAS/DeepEval: dependencias pesadas y métricas menos transparentes. |

---

## 3. Arquitectura del Sistema

```mermaid
flowchart TB
    subgraph Ingestion["1. Pipeline de Ingesta (Offline / Incremental)"]
        PDF["PDFs en data/raw/<br/>(regulation/ y papers/)"] --> Parse["PDF Parser<br/>(PyMuPDF + chequeo texto)"]
        Parse --> Classify["Clasificador / Metadata<br/>(doc_type, lang, sha256)"]
        Classify --> Chunk["Chunker por Dominio<br/>(Legal vs. Académico)"]
        Chunk --> EmbedDoc["EmbeddingProvider<br/>(RETRIEVAL_DOCUMENT)"]
        EmbedDoc --> Qdrant[("Qdrant Local<br/>(Vectores + Payload)")]
        Chunk --> BM25Idx[("Índice BM25 +<br/>Chunk Store en disco")]
    end

    subgraph Query["2. Pipeline de Consulta (Online)"]
        Q["Pregunta del usuario (ES)"] --> EmbedQ["EmbeddingProvider<br/>(RETRIEVAL_QUERY)"]
        EmbedQ --> VecSearch["Vector Search<br/>(Top-K Qdrant)"]
        Q --> BM25Search["Keyword Search<br/>(Top-K BM25)"]
        VecSearch --> RRF["Reciprocal Rank Fusion<br/>(RRF)"]
        BM25Search --> RRF
        RRF --> Rerank["Reranker<br/>(FlashRank / Gemini / None)"]
        Rerank --> Gen["Generator<br/>(Gemini + Pydantic v2)"]
        Gen --> Verify["Verificador de Citas<br/>(Python Determinístico)"]
        Verify --> Out["Respuesta + Citas Verificadas<br/>+ RetrievalTrace (Debug)"]
    end

    Qdrant -.-> VecSearch
    BM25Idx -.-> BM25Search
```

---

## 4. Flujo de Ingesta (Offline)

1. **Descubrimiento y Hashing (`sha256`):**
   - Escanea `data/raw/` (`regulation/` y `papers/`, o inferencia automática + override en un `manifest.yaml` opcional).
   - Calcula el `sha256` de cada PDF para soportar **ingesta incremental**: si un archivo no cambió y la configuración de chunking/embedding es la misma, se salta; si cambió, se borran sus chunks previos antes de re-indexar.
2. **Parsing y Diagnóstico de Calidad (`PyMuPDF`):**
   - Extrae texto página por página conservando `page_number` (1-indexed).
   - Detecta páginas con texto casi vacío (`< 30` caracteres útiles) y las registra en el reporte de ingesta como posibles páginas escaneadas/imágenes.
   - Limpia ruido repetitivo (saltos de línea rotos por guiones de corte de palabra, espacios múltiples, headers/footers obvios si aplica).
3. **Chunking Adaptado por Dominio:**
   - **Estrategia A — Baseline (`recursive`):** corte recursivo por párrafos/oraciones con tamaño configurable (ej. ~800 chars) y overlap (~120 chars). Sirve como punto de referencia en evaluación.
   - **Estrategia B — Normativa (`legal`):** detecta encabezados de estructura legal (`TÍTULO`, `CAPÍTULO`, `ARTÍCULO N°` / `Art. N°` / puntos de Comunicaciones BCRA). Cada artículo se mantiene íntegro como unidad si cabe en el límite máximo (ej. ~1500 chars); si es muy largo, se sub-divide con overlap preservando en **todos** los sub-chunks la jerarquía (`section_path`, `article`).
   - **Estrategia C — Académico (`academic`):** usa encabezados Markdown (`pymupdf4llm`) y límites de párrafo, propagando `section_title` y rango de páginas (`page_start`, `page_end`), con opción de marcar o excluir secciones de `References` / `Bibliografía` para no contaminar el retrieval.
4. **Modelo de datos de `Chunk` (Pydantic v2):**
   - `chunk_id: str` (determinístico, ej. `{doc_id}_p{page}_c{idx}`)
   - `doc_id: str` (hash corto o slug del archivo)
   - `filename: str`
   - `doc_type: Literal["regulation", "academic"]`
   - `language: Literal["es", "en"]`
   - `page_start: int`, `page_end: int`
   - `section: str | None` (ej. `"Título II - Capítulo 3"` o `"3.2 Credit Risk Models"`)
   - `article: str | None` (ej. `"Artículo 14"`, solo para normativa)
   - `text: str`
   - `char_count: int`
5. **Indexación Dual:**
   - **Qdrant local (`data/index/qdrant/`):** embeddings generados en batches con `task_type="RETRIEVAL_DOCUMENT"` y dimensionalidad configurable (default `768` vía Matryoshka para balancear velocidad/espacio y calidad). Distancia `Cosine`. Payload guarda toda la metadata del `Chunk`.
   - **Índice BM25 (`data/index/bm25.pkl` o JSON):** tokenización normalizada (lowercase, sin acentos para español, preservando números y códigos como `27.349`, `717-17`, `A6885`, `P2P`).
   - **Registro de ingesta (`data/index/manifest.json`):** guarda versión de chunker, modelo de embedding, dimensiones y hashes de archivos procesados.

---

## 5. Flujo de Consulta (Online)

1. **Configuración por consulta (`QueryConfig`):**
   - `mode`: `"vector" | "bm25" | "hybrid"` (default `"hybrid"`)
   - `top_k_vector`: ej. `20`, `top_k_bm25`: ej. `20`
   - `rrf_k`: `60` (constante estándar de Reciprocal Rank Fusion: $\text{score}(d) = \sum \frac{1}{k + \text{rank}_i(d)}$)
   - `reranker`: `"flashrank" | "gemini" | "none"` (default `"flashrank"`)
   - `top_k_final`: ej. `6` chunks que entran al prompt del LLM
   - `filters`: filtros opcionales por `doc_type` (`regulation` / `academic`), `language` (`es` / `en`) o `filename`.
2. **Retrieval + Fusión + Reranking:**
   - Cada etapa construye un objeto **`RetrievalTrace`** que conserva:
     - Candidatos de Vector Search (con `vector_score` y `vector_rank`)
     - Candidatos de BM25 (con `bm25_score` y `bm25_rank`)
     - Ranking fusionado RRF (con `rrf_score` y `rrf_rank`)
     - Ranking final post-reranker (con `rerank_score` y `final_rank`)
     - Latencias por etapa en ms.
3. **Generación con Citas Estrictas (`Gemini` + Pydantic v2):**
   - Los `top_k_final` chunks se inyectan en el prompt con etiquetas `[C1]`, `[C2]`, ..., `[C6]`, incluyendo su archivo, página y sección/artículo.
   - El LLM responde con un schema Pydantic v2 (`RawLLMResponse`):
     - `status: Literal["answered", "partial", "insufficient_evidence"]`
     - `answer: str` (siempre en español salvo que el usuario pida otro idioma, con citas inline `[C1]`, `[C2]`)
     - `citations: list[RawCitation]` donde cada `RawCitation` tiene `chunk_id: str` (ej. `"C1"`) y `quote: str` (fragmento literal extraído del chunk).
     - `missing_info: str | None` (qué faltó en los documentos si `status != "answered"`).
   - Se registra el uso de tokens y costo estimado (reutilizando el patrón de tu Paso 3).
4. **Verificación Determinística de Citas (Post-procesamiento):**
   - Para cada `RawCitation`:
     - Verifica que `chunk_id` pertenezca al set enviado al LLM (descarta/marca inválidas).
     - Resuelve `filename`, `page_start`/`page_end`, `section` y `article` desde el objeto `Chunk` real (fuente de verdad).
     - Verifica si `quote` existe dentro de `chunk.text` (match exacto o normalizado por espacios/puntuación con umbral alto) y marca `quote_verified: bool`.
   - **Regla de abstención:** si el LLM devuelve `insufficient_evidence`, o si `status == "answered"` pero no queda ninguna cita válida verificada, el sistema avisa explícitamente que no hay respaldo documental suficiente.

---

## 6. Evaluación y Debugging de RAG

### 6.1 Golden Dataset (`data/eval/golden_dataset.json`)
Un conjunto curado manualmente de **20–30 preguntas** representativas del dominio, cubriendo 4 categorías:
1. **Normativa exacta (ES):** consultas sobre artículos puntuales, límites, requisitos de `Ley 27.349`, `RG 717-17`, `Ley 21.526`, Comunicaciones BCRA o `CCyCN` (donde BM25 + chunking legal brillan).
2. **Conceptual / Cross-lingual (ES → EN):** preguntas en español cuya respuesta está en papers académicos en inglés (donde embeddings multilingües brillan).
3. **Síntesis multi-pasaje:** preguntas que requieren combinar 2+ fragmentos o documentos.
4. **Preguntas "trampa" / Fuera de corpus (3–5 casos):** preguntas plausibles sobre crowdlending cuya respuesta **no está** en los 28 PDFs, para medir **Abstention Accuracy**.

Cada caso del dataset incluye: `id`, `question`, `category`, `expected_sources` (archivo + página/artículo esperado o palabras clave clave), `reference_answer` (breve guía humana) y `should_abstain: bool`.

### 6.2 Métricas en Dos Capas
1. **Capa de Retrieval (100% determinística, costo \$0, rápida):**
   - `Hit Rate@k`: ¿apareció al menos una fuente esperada en el top-k?
   - `Recall@k`: proporción de fuentes esperadas recuperadas en el top-k.
   - `MRR` (Mean Reciprocal Rank): qué tan arriba apareció la primera fuente correcta ($1/\text{rank}$).
   - Se mide antes y después del reranker para ver el impacto real del reranking.
2. **Capa de Generación (programática + LLM-as-a-Judge con Gemini + Pydantic v2):**
   - `Citation Validity Rate` (programática): % de citas con `chunk_id` válido y `quote` verificado en el texto.
   - `Abstention Accuracy` (programática): acierto en abstenerse cuando `should_abstain=True` y no abstenerse falsamente cuando `False`.
   - `Faithfulness` (1–5, LLM-as-a-Judge): ¿todo lo afirmado está respaldado por los chunks entregados?
   - `Answer Relevance` (1–5, LLM-as-a-Judge): ¿responde concretamente la pregunta del usuario?

### 6.3 Diagnóstico de Causa Raíz
Cada caso evaluado se clasifica automáticamente:
- `OK`: Retrieval OK y Generación OK.
- `RETRIEVAL_FAILURE`: La fuente esperada no llegó al `top_k_final` (problema de chunking, parsing, embeddings, BM25 o reranker).
- `GENERATION_FAILURE`: La fuente esperada **sí** estaba en `top_k_final`, pero el LLM falló en responder, alucinó o citó mal (problema de prompt, modelo o ruido en el contexto).
- `ABSTENTION_ERROR`: Alucinó en una pregunta fuera de corpus o se abstuvo teniendo la evidencia.

---

## 7. Estructura del Proyecto

```text
lencord_rag/
├── _docs/
│   ├── SPEC.md                 # Esta especificación
│   └── tasks.md                # Backlog incremental de tareas
├── data/
│   ├── raw/                    # PDFs originales (ignorados por git si pesan mucho)
│   │   ├── regulation/         # Leyes, CCyCN, RG 717-17, Comunicaciones BCRA
│   │   └── papers/             # Papers académicos, libros e informes
│   ├── index/                  # Índices locales generados (Qdrant, BM25, manifest)
│   └── eval/
│       ├── golden_dataset.json # Preguntas curadas de evaluación
│       └── reports/            # Resultados JSON/MD de corridas comparativas
├── src/
│   └── lencord_rag/
│       ├── __init__.py
│       ├── config.py           # Settings con pydantic-settings (.env)
│       ├── models.py           # Modelos Pydantic v2 (Document, Chunk, Trace, Answer, Eval)
│       ├── ingestion/
│       │   ├── loader.py       # Extracción PyMuPDF + chequeo de calidad de texto
│       │   ├── chunkers.py     # Chunker baseline, legal (artículos) y académico (secciones)
│       │   └── pipeline.py     # Orquestador incremental con hashing sha256
│       ├── embeddings/
│       │   ├── base.py         # EmbeddingProvider Protocol
│       │   └── gemini.py       # Implementación google-genai (batching, task_type, retries)
│       ├── retrieval/
│       │   ├── vector_store.py # Qdrant local (upsert, delete by doc, search + filtros)
│       │   ├── bm25_store.py   # Índice BM25 persistido + tokenizador ES/EN
│       │   ├── fusion.py       # Reciprocal Rank Fusion (RRF)
│       │   ├── reranker.py     # Reranker Protocol + FlashRank + Gemini + None
│       │   └── retriever.py    # Orquestador que devuelve RetrievalTrace completo
│       ├── generation/
│       │   ├── prompts.py      # System/User prompts con reglas estrictas de citas
│       │   ├── generator.py    # Llamada Gemini Structured Output + tracking tokens/costos
│       │   └── verifier.py     # Verificación determinística de citas y abstención
│       ├── evaluation/
│       │   ├── metrics.py      # Hit@k, Recall@k, MRR, Citation Validity, diagnóstico raíz
│       │   ├── judge.py        # LLM-as-a-Judge con Pydantic v2
│       │   └── runner.py       # Corre experimentos y compara reportes
│       ├── cli.py              # CLI con typer + rich (ingest, ask, inspect, eval)
│       └── ui/
│           └── app.py          # App Streamlit (chat + panel lateral de scores y citas)
├── tests/                      # Unit & integration tests con pytest (mocks para APIs)
├── pyproject.toml              # Gestión de dependencias con uv
├── .env.example                # GEMINI_API_KEY, modelos, parámetros por defecto
└── .gitignore
```

---

## 8. Dependencias Principales (`uv`)

- **Core y LLM:** `google-genai`, `pydantic`, `pydantic-settings`, `tenacity`
- **Parsing PDF:** `pymupdf`, `pymupdf4llm`
- **Vector DB y Búsqueda:** `qdrant-client`, `rank-bm25`
- **Reranking:** `flashrank`
- **Interfaces:** `typer`, `rich`, `streamlit`
- **Dev / Testing:** `pytest`, `ruff`
