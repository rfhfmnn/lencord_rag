# AGENTS.md — `lencord_rag`

Guía operativa para todos los agentes que colaboran en **`lencord_rag`**, una aplicación de Question Answering (**RAG**) estrictamente fundamentada sobre un corpus bilingüe (ES/EN) de **crowdlending / préstamos P2P y normativa argentina**.

> **Fuentes de verdad obligatorias:** antes de diseñar, implementar o verificar cualquier cambio, leer [`_docs/SPEC.md`](_docs/SPEC.md) y [`_docs/tasks.md`](_docs/tasks.md).

---

## 1. Principios del Proyecto

1. **Aprendizaje primero (*Glass-Box RAG*):** este proyecto corresponde al Paso 4 (Retrieval, Embeddings, and RAG). **No usar LangChain ni LlamaIndex** ni frameworks "caja negra". Implementar explícitamente cada pieza (chunking, BM25, RRF, verificación de citas, métricas de evaluación).
2. **Explicar el *porqué* y los *tradeoffs*:** al proponer o implementar decisiones técnicas relevantes, explicar brevemente las alternativas y por qué se eligió esa solución.
3. **Fundamentación estricta y citas verificables:** el LLM **nunca** es la fuente de verdad para archivo, página o artículo. Las citas se validan determinísticamente en Python contra el almacén de chunks, y ante falta de evidencia el sistema **se abstiene**.
4. **Desarrollo incremental (Spec-Driven):** implementar **una tarea del backlog a la vez** (`_docs/tasks.md`), con criterios de aceptación verificables y tests antes de pasar a la siguiente.
5. **Core desacoplado:** toda la lógica RAG vive en `src/lencord_rag/` sin depender de la CLI (`typer`) ni de la UI (`streamlit`).

---

## 2. Stack y Convenciones Técnicas (Override de proyecto)

> **Importante:** algunos agentes genéricos en `.agent/agents/` mencionan herramientas por defecto como `Vitest`, `TypeScript`, `npm`, `Poetry`, `Black` o `Click`. En este repositorio **siempre prevalecen las convenciones de esta sección**.

- **Lenguaje:** Python 3.11+ con type hints completos (`from __future__ import annotations`, `Protocol`, `Literal`, `Pydantic v2`).
- **Gestor de dependencias y entorno:** `uv` (`pyproject.toml`, layout `src/lencord_rag/`). Nunca usar `pip install` global ni `poetry`.
- **Linting y formato:** `uv run ruff check .` y `uv run ruff format --check .`.
- **Testing:** `uv run pytest` (nunca `vitest`/`npm`). Los tests unitarios **deben mockear** llamadas a la API de Gemini para ser rápidos, determinísticos y costo \$0; usar `tmp_path` para Qdrant local y BM25.
- **LLM y Embeddings:** `google-genai` (`gemini-2.5-flash` para generación con structured outputs Pydantic v2 y tracking de tokens/costos; `gemini-embedding-001` detrás de `EmbeddingProvider` `Protocol`).
- **Parsing PDF:** `pymupdf` (`fitz`) + `pymupdf4llm` (sin `docling`/PyTorch en v1).
- **Retrieval Híbrido y Reranking:** `qdrant-client` en modo local en disco (sin Docker) + `rank-bm25` + RRF manual + `flashrank` (ONNX CPU) detrás de `Reranker` `Protocol`.
- **Interfaces:** CLI con `typer` + `rich`; UI web liviana con `streamlit`.
- **Secretos y datos:** nunca commitear `.env`, API keys ni índices generados en `data/index/`. Los PDFs del corpus viven en `data/raw/regulation/` y `data/raw/papers/`.

---

## 3. Catálogo de Agentes Disponibles (`.agent/agents/`)

| Agente | Rol en `lencord_rag` | Cuándo invocarlo | Reglas específicas en este repo |
| :--- | :--- | :--- | :--- |
| **`pm`** | Refinamiento de tareas y criterios de aceptación | Antes de arrancar una tarea compleja o ambigua de `_docs/tasks.md` | Define criterios binarios (verificables sí/no), edge cases (ej. PDFs vacíos, citas inválidas, corpus bilingüe) y alcance explícito. **No escribe código.** |
| **`ai-engineer`** | Arquitectura y diseño del pipeline RAG y evaluación | Decisiones de embeddings (`task_type`, Matryoshka), chunking legal vs. académico, BM25/RRF, reranking, prompts de grounding/abstención y LLM-as-a-Judge | Prioriza trazabilidad (`RetrievalTrace`), reproducibilidad de experimentos y separación entre métricas de retrieval y generación. |
| **`python-pro`** | Diseño idiomático Python 3.11+, tipado y `Protocol`s | Al crear interfaces (`EmbeddingProvider`, `Reranker`, `BaseChunker`), modelos Pydantic v2, manejo de errores/retries o refactorizar módulos core | Usar `uv`, `ruff`, `pytest`, `typer`/`rich` (ignorar menciones a `poetry`, `black`, `click`). |
| **`software-engineer`** | Implementación incremental de una tarea a la vez | Para ejecutar una tarea refinada de `_docs/tasks.md` dentro de su alcance exacto | Implementa contra los criterios de aceptación sin cambiarlos, escribe tests en `pytest`, valida con `uv run pytest` y `uv run ruff check .` (ignorar `vitest`/`npm`). |
| **`qa-engineer`** | Verificación independiente con veredicto `PASS` / `FAIL` | Al terminar una tarea o fase, antes de marcarla como completada en `_docs/tasks.md` | **No modifica código.** Verifica cada criterio contra la ejecución real usando `uv run pytest` y `uv run ruff check .` (ignorar `vitest`/`tsc`). Señala gaps de cobertura y edge cases no testeados. |
| **`debugger`** | Diagnóstico sistemático de causa raíz | Ante bugs, errores de parsing/indexación, o regresiones de calidad RAG | En fallos de calidad RAG, inspeccionar `RetrievalTrace` para aislar si el problema es de **parsing/chunking**, **retrieval (vector/BM25/RRF)**, **reranking** o **generación/citas**. |

---

## 4. Flujo de Trabajo Recomendado por Tarea

```text
1. Selección      → Elegir la siguiente tarea pendiente en _docs/tasks.md
2. Grooming       → [pm] Clarificar criterios de aceptación, edge cases y límites (si hace falta)
3. Diseño RAG     → [ai-engineer] Validar decisiones de retrieval/chunking/prompts/eval (si aplica)
4. Implementación → [software-engineer] o [python-pro] Implementar + escribir tests en pytest
5. Verificación   → [qa-engineer] Ejecutar checks y emitir veredicto PASS / FAIL
6. Resolución     → Si FAIL o hay bugs/regresiones → [debugger] aislar causa raíz y volver a paso 4
7. Cierre         → Marcar tarea `[x]` en _docs/tasks.md solo tras QA: PASS
```

---

## 5. Comandos Estándar de Verificación

Todo agente que implemente o verifique código debe ejecutar estos comandos desde la raíz del repositorio (una vez completada la Fase 0):

```powershell
# Sincronizar entorno y dependencias
uv sync

# Linter y chequeo de formato
uv run ruff check .
uv run ruff format --check .

# Suite de tests (unitarios + integración local sin llamadas reales a APIs)
uv run pytest

# Comandos propios del proyecto (disponibles a partir de Fases 1, 5 y 6)
uv run lencord-rag ingest
uv run lencord-rag ask "¿Qué límites establece la RG 717-17?" --debug
uv run lencord-rag eval run --name baseline
uv run streamlit run src/lencord_rag/ui/app.py
```

---

## 6. Reglas de Higiene del Repositorio

- **No modificar el corpus original:** los 28 PDFs en `data/raw/` son de solo lectura.
- **No tocar `_docs/SPEC.md` silenciosamente:** si durante la implementación surge un cambio de arquitectura o un tradeoff nuevo, proponerlo explícitamente antes de actualizar la especificación.
- **Trazabilidad en evaluación:** nunca sobreescribir reportes de experimentos previos en `data/eval/reports/`; guardar cada corrida con nombre/timestamp para poder comparar `baseline` vs. `hybrid` vs. `hybrid+rerank`.
