# Chunking Strategies: Complete Reference

This guide documents how chunking and embedding fit into the Granite Docling v2
pipeline, how the retained strategies differ, how to choose one, and how to
interpret the evaluation artifacts.

## Current implementation

The project separates document understanding from retrieval preparation:

1. Granite Docling v2 2B converts each PDF/image page to structured DocLang.
2. Docling deserializes DocLang into a `DoclingDocument`.
3. `HierarchicalChunker` creates structure-aware chunks for exports.
4. The configured production strategy creates embedding vectors.
5. Qdrant stores chunk text, vectors, document metadata, and image references.
6. Evaluation workflows compare alternative models and strategies without
   changing the stored production collection.

Document conversion and retrieval are intentionally decoupled. A better OCR
model changes document content, while a better embedding strategy changes
retrieval quality; evaluate those dimensions separately.

## Quick reference

| Strategy | Split timing | Context | Memory | Throughput | BGE-M3 | Jina v4 | Snowflake | MiniLM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Traditional | Before embedding | Per chunk | Low | Fast | Supported | Preferred fallback | Preferred | Preferred |
| Late | After token embedding | Whole document | High | Slow | Preferred | Approximation/fallback only | Fallback only | Fallback only |
| Hybrid | Model dependent | Configurable | Medium | Medium | Supported | Preferred | Supported | Supported |
| Hierarchical | Multiple passes/sizes | Multiple granularities | High | Slow | Supported | Supported | Supported | Supported |

The model-specific source of truth is
`ChunkingConfig.model_specific_settings` in
`src/docling_japanese_books/config.py`. The evaluator may use additional
fallback behavior implemented in `enhanced_chunking.py`.

## Strategy details

### 1. Late chunking

Late chunking reverses the usual split-then-embed sequence:

1. Tokenize the full document.
2. Generate token embeddings with document-wide model context.
3. Map chunk boundaries to token spans.
4. Mean-pool the tokens in each span.

Why it is useful:

- It preserves relationships across sentences and nearby chunks.
- It is well suited to long Japanese prose, historical commentary, and queries
  that require context from more than one adjacent passage.
- BGE-M3 exposes the token-level data needed for the production implementation.

Trade-offs:

- The full document must be embedded, so memory use is higher.
- Long documents may exceed practical context or memory limits.
- Token offsets and character boundaries require validation; fallback behavior
  must not silently return uncontextualized or truncated vectors.
- It is not universally supported by every embedding model.

Production use:

```python
from docling_japanese_books.vector_db import QdrantVectorDB

store = QdrantVectorDB()
try:
    ok = store.insert_document_with_late_chunking(
        doc_id="document-id",
        full_document=markdown_text,
        metadata=metadata,
        max_chunk_length=800,
    )
finally:
    store.close()
```

The normal processor calls this path for BGE-M3 because
`ChunkingConfig.use_late_chunking` is enabled by default. Keep the traditional
path available as an operational fallback.

### 2. Traditional chunking

Traditional chunking splits the `DoclingDocument` first and embeds each resulting
text chunk independently.

Use it when:

- memory is limited;
- throughput is more important than long-range context;
- the embedding model does not expose token-level vectors;
- keyword-like or local passage retrieval is the main workload;
- a stable baseline is needed for benchmarking.

Japanese-aware splitting tries to respect:

- Japanese sentence endings such as `。`, `！`, and `？`;
- Western punctuation in mixed-language documents;
- Japanese quote endings;
- chunk overlap across sentence boundaries;
- mixed kanji, hiragana, katakana, Latin text, and numerals.

Defaults:

```text
maximum chunk size: 512 tokens
chunk overlap:      50 tokens
minimum length:     20 tokens
```

Trade-offs:

- It is the fastest and most portable strategy.
- It loses semantic relationships outside each individual chunk.
- Boundary choices can separate names, honorifics, references, or table
  explanations from the content they qualify.

Production insertion:

```python
store.insert_document(
    doc_id="document-id",
    text_chunks=chunk_texts,
    metadata=metadata,
    chunk_metadata=chunk_metadata,
)
```

### 3. Hybrid chunking

Hybrid chunking chooses a preferred strategy and falls back predictably:

```text
BGE-M3:   late -> hybrid -> traditional
Jina v4:  hybrid -> traditional
Snowflake: traditional -> hybrid
MiniLM:   traditional -> hybrid
```

The Jina implementation can provide task-aware initialization (for example,
`retrieval`) and does not assume that all SentenceTransformer wrappers expose
the same token-level API.

Use hybrid when:

- one service supports several embedding models;
- a reliable fallback is required in production;
- model capabilities differ across installed versions;
- mixed queries include both semantic and local passage retrieval.

The strategy factory is:

```python
from docling_japanese_books.enhanced_chunking import create_chunking_strategy

chunker = create_chunking_strategy(
    "jinaai/jina-embeddings-v4",
    "hybrid",
    task="retrieval",
)
chunks, embeddings = chunker.process_document(document, 512)
```

Do not hide a model failure by silently changing semantics. The evaluator
records whether a fallback was used; production logs should do the same.

### 4. Hierarchical chunking

Hierarchical evaluation creates several representations of the same document:

```text
200-token chunks -> fine-grained passages
400-token chunks -> section-level passages
800-token chunks -> chapter/context-level passages
```

Each emitted chunk is labeled with its granularity so evaluation reports can
distinguish retrieval behavior by size.

Use it for:

- research and A/B testing;
- collections containing both lookup queries and broad conceptual queries;
- deciding the production chunk size for a new corpus.

Do not use it as the default for large corpora without a clear requirement.
It creates more vectors, more storage, and more insertion work.

## Model-specific considerations

### BGE-M3

- 1,024 dimensions.
- Best-supported production late-chunking model in this repository.
- Multilingual behavior is useful for historical and modern Japanese.
- The full-document context comes with the highest memory requirement.

### Jina Embeddings v4

- 2,048 dimensions in the documented configuration.
- Task-aware initialization uses `retrieval`.
- The wrapper supports quantization-aware evaluation and hybrid/traditional
  strategies.
- A 2,048-dimensional collection cannot share storage with the default
  1,024-dimensional BGE-M3 collection.

### Snowflake Arctic Embed L v2.0

- 1,024 dimensions.
- Traditional chunking is the documented preferred strategy.
- Useful as a same-dimension comparison against BGE-M3.
- Results from older reports should be reproduced after conversion/model
  changes rather than treated as universal Japanese-language rankings.

### MiniLM-L6-v2

- 384 dimensions.
- Lightweight baseline for traditional embedding.
- Useful for checking whether complexity is justified.
- Requires its own collection dimension and should not be mixed into the
  BGE-M3 Qdrant collection.

## Qdrant integration

Qdrant is the only production vector store. Its Rust core is accessed with the
Python `qdrant-client`.

### Local storage

```bash
export QDRANT_DEPLOYMENT_MODE=local
uv run docling-japanese-books process test_docs/
```

The persistent directory is `.database/qdrant`. No Docker, etcd, or MinIO stack
is required.

### Remote storage

```bash
export QDRANT_DEPLOYMENT_MODE=remote
export QDRANT_URL=https://your-cluster.qdrant.io
export QDRANT_API_KEY=your-key
```

### Collection constraints

The collection contains one unnamed vector definition with:

- cosine distance;
- 1,024 dimensions by default;
- payload fields for document/chunk identification and image metadata.

At initialization the code verifies:

1. that the loaded embedding model reports the configured dimension;
2. that an existing collection has the same dimension;
3. that the collection does not use an incompatible named-vector layout.

Changing models without changing collections raises an explicit error.

### Reprocessing behavior

Insertion replaces a document with a delete-and-upsert workflow:

1. generate and validate all new points;
2. select and delete prior points whose `document_id` matches;
3. upsert the replacements and wait for acknowledgement.

Point generation is completed before deletion, reducing the chance that a model
or payload error destroys the prior index. An upsert failure after deletion
still requires a rerun. No in-place Milvus/Zilliz migration is attempted.

## Japanese-specific processing

The configuration includes rules for:

- mixed kanji, hiragana, katakana, Latin script, and punctuation;
- standard Japanese sentence terminators;
- Western sentence terminators in mixed-language passages;
- Japanese quotation endings;
- honorific and sentence-boundary preservation;
- image references/captions in enhanced chunks.

The VLM performs OCR and structure recognition, but chunking quality still
depends on the exported `DoclingDocument`. Inspect Markdown and JSON for a
representative page before evaluating retrieval metrics.

## Quantization reference

Run:

```bash
uv run python scripts/quantization_analysis.py
```

The script models full-precision, float16, bfloat16, INT8, INT4, binary, PQ,
and SQ storage. It accepts collection assumptions in code and emits a report
based on:

- books and pages per book;
- characters per page;
- chunk size and overlap;
- embedding dimension;
- quantization method.

Recommendations are workload-dependent:

- **Float32**: baseline for correctness and debugging.
- **Float16/BFloat16**: first candidates for production compression.
- **INT8/SQ8**: useful cost/throughput trade-off after recall validation.
- **INT4/binary**: benchmark-only until representative Japanese recall proves
  acceptable.

Quantization estimates do not include filesystem overhead, Qdrant indexes,
payload storage, replicas, or application-specific filtering overhead.

## Choosing a strategy

### Quality first

Choose BGE-M3 late chunking when:

- memory is available;
- context crossing chunk boundaries matters;
- the corpus is predominantly prose or technical narrative;
- retrieval quality is more important than ingestion speed.

### Performance first

Choose traditional chunking when:

- large batches must finish quickly;
- documents are already short/sectioned;
- queries usually target one local passage;
- evaluation or operational infrastructure has constrained memory.

### Multi-model production

Choose hybrid behavior and isolate each embedding dimension into a separate
collection. Record the model and strategy in Qdrant payloads and evaluation
reports.

### Research

Use hierarchical chunking plus the full evaluator. Test at least one Japanese
literary/historical document and one technical/mixed-language document.

## Running comparisons

```bash
# Existing BGE-M3 comparison entry point.
uv run docling-japanese-books evaluate

# Config/model/strategy analysis.
uv run docling-japanese-books chunking analyze
uv run docling-japanese-books chunking capabilities

# Broader evaluation scripts.
uv run python scripts/evaluate_all_chunking_strategies.py
uv run python scripts/evaluate_snowflake_arctic.py
```

Useful options:

```bash
uv run docling-japanese-books evaluate \
  --documents my_japanese_documents.json \
  --output detailed_results.json \
  --verbose
```

Persist the source document set and dependency versions with each benchmark.
An evaluation result is reproducible only when the corpus, query set, model
revision, chunk boundaries, and metric implementation are known.

## Troubleshooting

### “Strategy not supported by model”

Inspect:

```bash
uv run docling-japanese-books chunking capabilities --model MODEL
```

Use hybrid or traditional fallback rather than assuming all
SentenceTransformer wrappers expose token embeddings.

### “Embedding dimension does not match”

Do not resize an existing vector collection. Create/reconfigure a collection
for the model's actual dimension, then reprocess the documents.

### Out of memory during late chunking

Options, in order:

1. lower the document or batch size;
2. lower the late chunk size;
3. use traditional or hybrid chunking;
4. run evaluation on a smaller representative subset.

### Poor Japanese context preservation

Check:

- Granite v2 Markdown/JSON output before embedding;
- sentence boundaries and quote handling;
- chunk size and overlap;
- whether late chunking really ran rather than a traditional fallback;
- queries from the same Japanese register/domain as the corpus.

### Inconsistent results across models

Keep the document set, query set, prompt, chunk boundaries, and metrics fixed.
Record model revision, task setting, dimension, and Qdrant collection. Compare
raw similarities and per-query rankings, not only aggregate percentages.

## Migration from older project versions

### Chunking

1. Reproduce current traditional results as a baseline.
2. Enable hybrid for the same corpus.
3. Evaluate BGE-M3 late chunking on a representative subset.
4. Record memory, throughput, recall/ranking metrics, and fallback use.
5. Roll out only the strategy that improves the target workload.

### Vector storage

There is no in-place Milvus/Zilliz to Qdrant migration:

1. configure Qdrant local or remote mode;
2. choose or create the correct-dimension collection;
3. process source documents into Qdrant;
4. compare a fixed search query set;
5. retire the old index only after validating retrieval and metadata.

### Rollback

Keep the Qdrant collection name/version and model configuration together.
Rollback by selecting the previous model/strategy only with a collection whose
dimension and payload were created for that model. Do not point a previous
model at a collection created for another dimension.

## Validation checklist

- Granite conversion succeeds on at least one representative Japanese page.
- JSON, Markdown, HTML, and JSONL exports are readable.
- JSONL parses as one JSON object per line.
- Image hashes, captions, and descriptions survive exports and payloads.
- Qdrant reports the expected vector dimension and count.
- Reprocessing a document replaces rather than duplicates points.
- Search returns expected document IDs and similarity scores.
- Evaluation records strategy, model, dimension, query set, and fallback use.
- All tests, Ruff checks, and the package build pass.
