import os

import tree_sitter_java
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from tree_sitter import Language, Parser

print("Setting up local Qdrant and Embedding model...")
qdrant_client = QdrantClient(path="./qdrant_java_storage")
embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
TRANSFORMER_DIMENSION = 384
COLLECTION_NAME = "dummy_codebase"

qdrant_client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=TRANSFORMER_DIMENSION, distance=Distance.COSINE),
)

JAVA_LANGUAGE = Language(tree_sitter_java.language())
parser = Parser(JAVA_LANGUAGE)


def ingest_repo(repo_path):
    points = []
    point_id = 1

    print(f"Parsing repository at: {repo_path}")

    for root, _, files in os.walk(repo_path):
        for file in files:
            if file.endswith(".java"):
                file_path = os.path.join(root, file)
                relative_path = os.path.relpath(file_path, repo_path)

                with open(file_path, "r", encoding="utf-8") as f:
                    java_code = f.read()

                try:
                    # Tree-Sitter automatically splits along node boundaries (methods, classes)
                    chunks = splitter.chunks(java_code)

                    for chunk in chunks:
                        # Generate vector embedding for the code block
                        vector = embed_model.encode(chunk).tolist()

                        # Prepare metadata payload for RAG retrieval
                        payload = {"file_path": relative_path, "code_chunk": chunk}

                        points.append(
                            PointStruct(id=point_id, vector=vector, payload=payload)
                        )
                        point_id += 1

                except Exception as e:
                    print(f"Skipping {relative_path} due to parsing error: {e}")

    if points:
        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"Successfully chunked and indexed {len(points)} nodes into Qdrant!")
    else:
        print("No code files found or successfully indexed.")


if __name__ == "__main__":
    PROJECT_DIR = "./dummy-java"

    if not os.path.exists(PROJECT_DIR):
        os.makedirs(PROJECT_DIR)
        with open(f"{PROJECT_DIR}/Calculator.java", "w") as f:
            f.write(
                "public class Calculator {\n    public int add(int a, int b) {\n        return a + b;\n    }\n}"
            )

    ingest_repo(PROJECT_DIR)
