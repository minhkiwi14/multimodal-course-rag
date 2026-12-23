"""Embed chunks locally and store their text and metadata in local Qdrant."""

import argparse
import hashlib
import itertools
import json
import os
import time
import uuid
from contextlib import closing
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer

from observability import cli_trace, traced
from progress import Progress

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "processed" / "chunks_refined" / "chunks.jsonl"
INDEX = ROOT / "indexes" / "course_materials_refined"
CACHE = ROOT / "models" / "fastembed"
MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "chunks"
DIMENSIONS = 384
TOKEN_LIMIT = 512


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(
        data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(0.25 * (2 ** attempt), 2))


def point_id(chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "rag-chunk:" + chunk_id))


def batches(iterator, size):
    while batch := list(itertools.islice(iterator, size)):
        yield batch


@traced("embedding_model_load")
def load_index_embedding(providers, threads):
    return TextEmbedding(model_name=MODEL, cache_dir=str(CACHE), threads=threads, providers=providers)


@traced("document_embedding_batch")
def embed_index_batch(embedding, texts, batch_size):
    return list(embedding.embed(texts, batch_size=batch_size))


@traced("vector_index_upsert")
def upsert_index_batch(client, points):
    return client.upsert(collection_name=COLLECTION, points=points, wait=True)


@traced("indexing")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "directml"), default="cpu")
    parser.add_argument("--gpu-id", type=int, default=0,
                        help="DirectML adapter number")
    parser.add_argument("--input", type=Path, default=INPUT,
                        help="input chunk JSONL")
    parser.add_argument("--index", type=Path,
                        default=INDEX, help="index directory")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.threads <= 0 or args.gpu_id < 0:
        parser.error(
            "batch size and threads must be positive and GPU ID must be non-negative")
    input_path, index_path = args.input, args.index
    if not input_path.is_file():
        parser.error(f"Chunk file not found: {input_path}")

    with Progress("indexing") as progress:
        progress.update(
            "Loading local embedding model (first run may download it)")
        if args.device == "directml" and "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "DirectML is unavailable in this Python environment; see INDEXING.md")
        providers = [("DmlExecutionProvider", {
                      "device_id": args.gpu_id}), "CPUExecutionProvider"] if args.device == "directml" else ["CPUExecutionProvider"]
        embedding = load_index_embedding(providers, args.threads)
        if args.device == "directml" and "DmlExecutionProvider" not in embedding.model.model.get_providers():
            raise RuntimeError(
                "DirectML did not initialize; refusing to silently use CPU")
        progress.update(
            f"Using {args.device}" + (f" adapter {args.gpu_id}" if args.device == "directml" else ""))
        tokenizer = Tokenizer.from_str(embedding.model.tokenizer.to_str())
        tokenizer.no_truncation()
        tokenizer.no_padding()
        model_dir = Path(embedding.model._model_dir)
        progress.update("Hashing the input and embedding model")
        config = {"input_sha256": sha256_file(input_path), "model": MODEL,
                  "model_weights_sha256": sha256_file(model_dir / "model_optimized.onnx"),
                  "tokenizer_sha256": sha256_file(model_dir / "tokenizer.json"),
                  "dimensions": DIMENSIONS, "token_limit": TOKEN_LIMIT,
                  "distance": "cosine"}
        with input_path.open(encoding="utf-8") as source:
            total = sum(1 for _ in source)
        index_path.mkdir(parents=True, exist_ok=True)
        manifest_path = index_path / "manifest.json"
        checkpoint_path = index_path / "checkpoint.json"
        database_path = index_path / "qdrant"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest != config:
                raise RuntimeError(
                    "Existing index uses a different input or model. Choose a fresh index directory; the existing index was not modified.")
            if not checkpoint_path.exists():
                raise RuntimeError(
                    "Index is missing its checkpoint; inspect it before rebuilding.")
            if not database_path.exists() and json.loads(checkpoint_path.read_text(encoding="utf-8"))["processed"]:
                raise RuntimeError(
                    "Index is missing its database; inspect it before rebuilding.")
        else:
            if database_path.exists() or checkpoint_path.exists():
                raise RuntimeError(
                    "Existing index data has no manifest; inspect it before rebuilding.")
            write_json(manifest_path, config)
            write_json(checkpoint_path, {
                       "processed": 0, "truncated": 0, "complete": False})
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        processed = state["processed"]
        truncated = state["truncated"]
        starting_count = processed
        started = time.monotonic()
        with closing(QdrantClient(path=str(database_path))) as client:
            if not client.collection_exists(COLLECTION):
                if processed:
                    raise RuntimeError(
                        "Checkpoint exists but the Qdrant collection is missing")
                client.create_collection(COLLECTION, vectors_config=models.VectorParams(
                    size=DIMENSIONS, distance=models.Distance.COSINE))
            with input_path.open(encoding="utf-8") as source:
                skipped = sum(1 for _ in itertools.islice(source, processed))
                if skipped != processed:
                    raise RuntimeError("Checkpoint exceeds input length")
                for lines in batches(source, args.batch_size):
                    records = [json.loads(line) for line in lines]
                    texts = [record["text"] for record in records]
                    lengths = [len(result.ids)
                               for result in tokenizer.encode_batch(texts)]
                    if any(length > TOKEN_LIMIT for length in lengths):
                        raise ValueError(
                            "Input contains a chunk exceeding the model token limit; run prepare_index_chunks.py first")
                    order = sorted(range(len(texts)),
                                   key=lambda index: lengths[index])
                    sorted_vectors = embed_index_batch(embedding, [texts[index] for index in order], min(args.batch_size, 16))
                    if len(sorted_vectors) != len(records):
                        raise RuntimeError(
                            "Embedding count does not match input count")
                    vectors = [None] * len(records)
                    for index, vector in zip(order, sorted_vectors):
                        vectors[index] = vector
                    points = []
                    for record, vector, token_count in zip(records, vectors, lengths):
                        if vector is None or len(vector) != DIMENSIONS or not np.isfinite(vector).all() or not np.any(vector):
                            raise ValueError(
                                f"Invalid embedding for chunk {record['chunk_id']}")
                        payload = {**record, "embedding_token_count": token_count,
                                   "embedding_truncated": token_count > TOKEN_LIMIT}
                        points.append(models.PointStruct(id=point_id(record["chunk_id"]),
                                                         vector=vector.tolist(), payload=payload))
                    upsert_index_batch(client, points)
                    processed += len(records)
                    truncated += sum(length >
                                     TOKEN_LIMIT for length in lengths)
                    write_json(checkpoint_path, {
                               "processed": processed, "truncated": truncated, "complete": False})
                    rate = (processed - starting_count) / \
                        max(time.monotonic() - started, 0.001)
                    eta_minutes = (total - processed) / \
                        rate / 60 if rate else 0
                    progress.update(
                        f"{args.device}: {processed:,}/{total:,} chunks indexed; about {eta_minutes:.0f} min remaining at current rate; {truncated:,} over the {TOKEN_LIMIT}-token model limit; latest {records[-1]['relative_path']}")
            actual = client.count(collection_name=COLLECTION, exact=True).count
            if actual != processed:
                raise RuntimeError(
                    f"Database contains {actual} points but {processed} input chunks were processed; possible duplicate IDs or incomplete index")
            write_json(checkpoint_path, {
                       "processed": processed, "truncated": truncated, "complete": True})
        print(json.dumps({"chunks": processed, "truncated_chunks": truncated, "dimensions": DIMENSIONS,
                          "model": MODEL, "database": str(database_path)}, indent=2))


if __name__ == "__main__":
    with cli_trace():
        main()
