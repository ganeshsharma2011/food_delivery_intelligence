# ==================================================
# Script Name : partD_build_index.py
# Owner       : Ganesh Sharma
# Purpose     : Build and verify the persistent Part D policy index
# Used In     : Commit 11 local retrieval setup
# ==================================================

import json  # Formats the measured index details for the terminal.
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Demonstrates safe policy chunking.
from app.retrieval import build_collection, create_embeddings, load_policies, make_indexed_text, save_backend_config, validate_embeddings, category_query  # Reuses the shared retrieval implementation.


def chunk_summary(policies):  # Measures policy lengths and 300-character chunk counts.
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)  # Uses the required demonstration size.
    original = [splitter.split_text(item["text"]) for item in policies]  # Splits original policy text for measurement.
    indexed = [splitter.split_text(item["indexed_text"]) for item in policies]  # Splits the ID-preserving indexed text.
    return {"longest_policy": max(map(lambda p: len(p["text"]), policies)), "longest_indexed": max(map(lambda p: len(p["indexed_text"]), policies)), "original_chunks": list(map(len, original)), "indexed_chunks": list(map(len, indexed))}  # Returns actual lengths and counts.


def _indexed_policies():  # Loads the complete policy set and its chunk measurements.
    policies = make_indexed_text(load_policies())  # Loads the validated document list and exact indexed strings.
    chunks = chunk_summary(policies)  # Measures lengths and split behavior.
    return policies, chunks  # Shares data for index creation.


def _embedding_data(policies):  # Creates and validates one vector for every policy.
    vectors = create_embeddings([item["indexed_text"] for item in policies])  # Creates vectors for the exact searchable strings.
    dimension = validate_embeddings(vectors, len(policies))  # Confirms vector count and normalization.
    return vectors, dimension  # Shares verified vector details.


def _index_result(policies, chunks, vectors, dimension):  # Builds the collection and validates its query.
    count = build_collection(policies, vectors)  # Rebuilds the named persistent cosine collection.
    config = save_backend_config(dimension)  # Stores the actual encoder for later query reuse.
    return {"count": count, "dimension": dimension, "backend": config, "chunks": chunks, "category_query": category_query()}  # Returns measured verification results.


def run_index_build():  # Validates policies, embeddings, collection, and category filtering.
    policies, chunks = _indexed_policies()  # Loads source policies and chunk measurements.
    vectors, dimension = _embedding_data(policies)  # Creates and checks actual vectors.
    return _index_result(policies, chunks, vectors, dimension)  # Builds the persistent index and tests its filter.


def main():  # Prints readable facts from the completed index build.
    result = run_index_build()  # Runs every build and validation step.
    print(json.dumps(result, indent=2, ensure_ascii=False))  # Displays the actual dimensions and query results.


if __name__ == "__main__":  # Runs only when called as a module or script.
    main()  # Starts the local index build.
