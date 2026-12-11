# Script Purpose
Inspect the existing help-centre policies, verify their identifiers and text, demonstrate that the short policies stay whole with a 300-character splitter, create normalized embeddings, and rebuild a persistent cosine-similarity Chroma collection without duplicate documents.

# Input
- `data/help_center.json`, containing 18 policy documents with `doc_id` and `text`.
- The embedding and vector-store dependencies listed in the Commit 11 blueprint.
- `chroma_store/` as the local persistent index location.

# Processing Steps
1. Load and validate all policies, unique IDs, text, category codes, and indexed text in the exact `doc_id: text` format.
2. Measure original and indexed text lengths and demonstrate chunking with a 300-character recursive splitter.
3. Generate normalized document embeddings with the selected embedding model, or use and report the permitted TF-IDF fallback if the model cannot be used.
4. Verify embedding count, dimension, finite values, and normalization where the embedding method supports it.
5. Rebuild the named Chroma collection with cosine distance, policy text, IDs, embeddings, and category metadata.
6. Run a category-filtered query, verify every returned category, and print the collection count and query results.

# Expected Output
- A persistent collection containing exactly 18 unique policies.
- Measured text lengths, chunk counts, embedding dimension, and successful validation results.
- A metadata-filtered query showing its filter, returned policy IDs, and cosine similarities.
- No changes to source datasets and no duplicate documents after a rebuild.

# Functions Plan
- `load_policies`: read and validate the existing policy documents.
- `make_indexed_text`: keep each policy ID in the indexed text.
- `check_policy_chunks`: measure lengths and demonstrate chunking without splitting these policies.
- `make_embeddings`: create normalized model embeddings or a documented TF-IDF fallback.
- `validate_embeddings`: check counts, dimensions, finite values, and normalization.
- `rebuild_collection`: recreate the named cosine collection and add each policy once.
- `check_category_query`: run and validate a category-filtered query.
- `main`: run the index build and print measured results.

# Mermaid Flowchart
```mermaid
flowchart TD
    A[Load policies] --> B[Validate IDs and indexed text]
    B --> C[Measure lengths and demonstrate chunking]
    C --> D[Create and validate embeddings]
    D --> E[Rebuild cosine Chroma collection]
    E --> F[Run category-filtered query]
    F --> G[Print measured index results]
```
