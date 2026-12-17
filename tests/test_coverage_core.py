from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from docling_japanese_books import downloader, enhanced_chunking, late_chunking, query, vector_db


class Progress:
    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, _task: object, **kwargs: Any) -> None:
        self.updates.append(kwargs)


def test_downloader_success_failures_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(downloader, "config", downloader.config.model_copy(deep=True))
    downloader.config.docling.artifacts_path = str(tmp_path)
    instance = downloader.ModelDownloader()
    progress = Progress()

    instance.hf_api = SimpleNamespace(repo_info=lambda **_kwargs: object())
    monkeypatch.setattr(downloader, "snapshot_download", lambda **kwargs: kwargs.get("local_dir", tmp_path / "cache"))
    result = instance._download_model("org/model", "conversion", "cache", "x", progress, 1, tmp_path / "local")
    assert result.success and result.model_path == tmp_path / "local"
    assert instance._download_model("org/model", "embedding", "cache", "x", progress, 1).success

    instance.hf_api = SimpleNamespace(repo_info=lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")))
    result = instance._download_model("org/model", "conversion", "cache", "x", progress, 1)
    assert not result.success and "not found" in (result.error or "")

    instance.hf_api = SimpleNamespace(repo_info=lambda **_kwargs: object())
    monkeypatch.setattr(
        downloader,
        "snapshot_download",
        lambda **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    result = instance._download_model("org/model", "embedding", "cache", "x", progress, 1)
    assert not result.success and "disk full" in (result.error or "")
    assert instance.get_model_info() == {
        "conversion": instance.config.docling.vlm_model,
        "embedding": instance.config.chunking.embedding_model,
    }


def test_downloader_batch_and_completion_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    instance = object.__new__(downloader.ModelDownloader)
    instance.logger = SimpleNamespace(info=lambda *_a, **_k: None, error=lambda *_a, **_k: None)
    instance.config = downloader.config.model_copy(deep=True)
    instance.models_dir = tmp_path
    instance.total_models = 2
    instance.downloaded_count = 0
    instance.console = downloader.Console()
    instance.download_conversion_model = lambda *_args: downloader.DownloadResult(True, tmp_path)
    instance.download_embedding_model = lambda *_args: downloader.DownloadResult(False, error="no")
    assert instance.download_all_models()["conversion"].success

    model = tmp_path / "org--model"
    assert not instance._conversion_model_complete(model)
    model.mkdir()
    (model / "config.json").write_text("{}")
    assert not instance._conversion_model_complete(model)
    (model / "model.safetensors").write_bytes(b"x")
    assert instance._conversion_model_complete(model)
    (tmp_path / "embeddings").mkdir()
    (tmp_path / "embeddings" / "file").write_text("x")
    assert instance.check_models_exist() == {"conversion": False, "embedding": True}


class TokenInputs(dict[str, torch.Tensor]):
    def to(self, _device: torch.device) -> "TokenInputs":
        return self


class FakeTransformerModule:
    def __init__(self) -> None:
        self.tokenizer = lambda *_args, **_kwargs: TokenInputs(
            input_ids=torch.arange(6).view(1, 6)
        )
        self.auto_model = lambda **_kwargs: SimpleNamespace(
            last_hidden_state=torch.arange(12, dtype=torch.float32).view(1, 6, 2)
        )


class FakeSentenceModel:
    def __init__(self, module: FakeTransformerModule | None = None) -> None:
        self.module = module

    def __getitem__(self, _index: int) -> FakeTransformerModule:
        if self.module is None:
            raise IndexError
        return self.module

    def encode(self, values: list[str], **kwargs: Any) -> Any:
        data = torch.arange(len(values) * 4, dtype=torch.float32).view(len(values), 4)
        if kwargs.get("convert_to_tensor"):
            return data
        return data.numpy()


def test_universal_late_chunking_model_and_pooling(monkeypatch: pytest.MonkeyPatch):
    fake = FakeSentenceModel(FakeTransformerModule())
    monkeypatch.setattr(enhanced_chunking, "SentenceTransformer", lambda *_a, **_k: fake)
    processor = enhanced_chunking.UniversalLateChunking("jina-embeddings-v4", task="retrieval")
    processor.load_model()
    processor.load_model()
    assert processor._supports_token_level
    embeddings = processor.get_token_embeddings("text")
    assert embeddings.shape == (1, 6, 2)

    chunks, spans = processor.chunk_document("一文です。二文です！三文", 8)
    assert chunks and all(end >= start for start, end in spans)
    for pooling in ("mean", "max", "cls"):
        assert processor.late_chunk_embeddings(embeddings, spans, "一文です。二文です！三文", pooling)
    with pytest.raises(ValueError, match="Unsupported"):
        processor.late_chunk_embeddings(embeddings, spans, "一文です。", "sum")

    monkeypatch.setattr(processor, "get_token_embeddings", lambda _doc: embeddings)
    result = processor.process_document("一文です。", 5)
    assert result[0]


def test_universal_chunking_fallbacks(monkeypatch: pytest.MonkeyPatch):
    processor = enhanced_chunking.UniversalLateChunking("standard")
    with pytest.raises(RuntimeError, match="loaded"):
        processor.get_token_embeddings("x")
    fake = FakeSentenceModel()
    monkeypatch.setattr(enhanced_chunking, "SentenceTransformer", lambda *_a, **_k: fake)
    processor.load_model()
    assert processor.get_token_embeddings("x").shape == (1, 1, 4)
    assert len(processor.late_chunk_embeddings(torch.ones((1, 1, 4)), [(0, 1)], "x")) == 1

    processor._supports_token_level = True
    processor.tokenizer = None
    with pytest.raises(RuntimeError, match="Tokenizer"):
        processor.get_token_embeddings("x")


def test_hybrid_and_factory_paths(monkeypatch: pytest.MonkeyPatch):
    model = FakeSentenceModel()
    monkeypatch.setattr(enhanced_chunking, "SentenceTransformer", lambda *_a, **_k: model)
    hybrid = enhanced_chunking.HybridChunkingStrategy("model", ["traditional"])
    hybrid.load_model()
    chunks, vectors = hybrid.traditional_chunking("first。 second", 50)
    assert len(chunks) == len(vectors)
    assert hybrid.process_chunks("one", 50)
    hierarchical = enhanced_chunking.HybridChunkingStrategy("model", ["hierarchical"])
    hierarchical.process_chunks = lambda _doc, max_length: ([str(max_length)], [np.array([max_length])])
    assert len(hierarchical.hierarchical_chunking("document")[0]) == 3
    assert hybrid.process_document("first")[0]
    late = enhanced_chunking.HybridChunkingStrategy("model", ["late"])
    late.late_chunker.process_document = lambda *_a: (["late"], [np.array([1])])
    assert late.process_document("x")[0] == ["late"]
    assert isinstance(enhanced_chunking.create_chunking_strategy("m"), enhanced_chunking.UniversalLateChunking)
    assert isinstance(enhanced_chunking.create_chunking_strategy("m", "hybrid"), enhanced_chunking.HybridChunkingStrategy)
    assert isinstance(enhanced_chunking.create_chunking_strategy("m", "hierarchical"), enhanced_chunking.HybridChunkingStrategy)
    with pytest.raises(ValueError, match="Unknown"):
        enhanced_chunking.create_chunking_strategy("m", "bad")


def test_late_chunking_transformers_and_pooling(monkeypatch: pytest.MonkeyPatch):
    processor = late_chunking.LateChunkingProcessor("model")
    monkeypatch.setattr(
        late_chunking.importlib,
        "import_module",
        lambda _name: SimpleNamespace(
            BGEM3FlagModel=lambda *_a, **_k: SimpleNamespace(
                encode=lambda values, **_kw: {"dense_vecs": np.ones((len(values), 2))}
            )
        ),
    )
    processor.load_model()
    tokens = processor.document_to_token_embeddings("text")
    assert tokens.shape == (1, 1, 2)
    assert len(processor.late_chunking(tokens, [(0, 4)], "text")) == 1
    processor.process_document = lambda *args, **kwargs: (["late"], [np.array([1])])
    assert processor.compare_with_traditional("text", ["one"])[1]

    processor = late_chunking.LateChunkingProcessor("model")
    monkeypatch.setattr(
        late_chunking.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("missing")),
    )
    fake_tokens = TokenInputs(input_ids=torch.arange(4).view(1, 4))
    monkeypatch.setattr(
        late_chunking.AutoTokenizer,
        "from_pretrained",
        lambda *_a, **_k: lambda *_x, **_y: fake_tokens,
    )
    fake_model = lambda **_kwargs: SimpleNamespace(
        last_hidden_state=torch.arange(8, dtype=torch.float32).view(1, 4, 2)
    )
    fake_model.to = lambda _device: fake_model
    monkeypatch.setattr(late_chunking.AutoModel, "from_pretrained", lambda *_a, **_k: fake_model)
    processor.load_model()
    embeddings = processor.document_to_token_embeddings("text", batch_size=2)
    assert embeddings.shape == (1, 8, 2)
    for pooling in ("mean", "max"):
        assert processor.late_chunking(embeddings, [(0, 2), (2, 4)], "text", pooling=pooling)
    with pytest.raises(ValueError, match="Unsupported"):
        processor.late_chunking(embeddings, [(0, 4)], "text", pooling="sum")
    assert processor.compare_with_traditional("text", ["one"])[1]


def _bare_db() -> vector_db.QdrantVectorDB:
    db = object.__new__(vector_db.QdrantVectorDB)
    db.logger = SimpleNamespace(info=lambda *_a, **_k: None, warning=lambda *_a, **_k: None)
    db.config = SimpleNamespace(
        chunking=SimpleNamespace(embedding_model="model", supports_late_chunking=lambda _x: True),
        database=SimpleNamespace(
            collection_name="documents",
            local_path="memory",
            qdrant_url="http://qdrant",
            qdrant_api_key="key",
            deployment_mode="local",
            embedding_dimension=2,
            get_connection_uri=lambda: "memory",
        ),
        docling=SimpleNamespace(artifacts_path="."),
    )
    db.embedding_model = SimpleNamespace(
        encode=lambda _text, **_kwargs: np.array([1.0, 2.0]), get_embedding_dimension=lambda: 2
    )
    return db


class FakeClient:
    def __init__(self) -> None:
        self.points: list[Any] = []
        self.existing = False
        self.named = False
        self.closed = False

    def collection_exists(self, _name: str) -> bool:
        return self.existing

    def get_collection(self, _name: str) -> Any:
        vectors = SimpleNamespace(size=3) if self.named else vector_db.VectorParams(size=2, distance=vector_db.Distance.COSINE)
        return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

    def create_collection(self, **kwargs: Any) -> None:
        self.created = kwargs

    def upsert(self, **kwargs: Any) -> None:
        self.points = kwargs["points"]

    def delete(self, **kwargs: Any) -> None:
        self.deleted = kwargs

    def query_points(self, **kwargs: Any) -> Any:
        return SimpleNamespace(points=[
            SimpleNamespace(
                payload={"text": "answer", "document_id": "doc", "chunk_index": 1},
                score=0.9,
            ),
            SimpleNamespace(payload=None, score=0.1),
        ])

    def count(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(count=1)

    def close(self) -> None:
        self.closed = True


def test_vector_db_operations(monkeypatch: pytest.MonkeyPatch):
    db = _bare_db()
    db.client = FakeClient()
    db.late_chunking = SimpleNamespace(
        process_document=lambda *_a, **_k: (["late"], [np.array([1.0, 2.0])])
    )
    db._ensure_collection()
    db.client.existing = True
    db.client.named = True
    with pytest.raises(RuntimeError, match="named"):
        db._ensure_collection()
    db.client.named = False
    db.client.get_collection = lambda _name: SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=vector_db.VectorParams(size=3, distance=vector_db.Distance.COSINE)
            )
        )
    )
    with pytest.raises(RuntimeError, match="dimensions"):
        db._ensure_collection()

    assert db.generate_embedding("x") == [1.0, 2.0]
    assert not db.insert_document("doc", [" "])
    assert db.insert_document(
        "doc", ["chunk"], {"file_path": "x"}, [{"images": [{"hash": "h"}]}]
    )
    assert db.insert_document_with_late_chunking("doc", "full", {"has_images": True})
    db.late_chunking.process_document = lambda *_a, **_k: ([], [])
    assert not db.insert_document_with_late_chunking("doc", "empty")
    results = db.search_similar("query", document_filter="doc")
    assert results[0]["document_id"] == "doc"
    assert db.get_collection_stats()["vectors_count"] == 1
    db.client.existing = False
    assert db.get_collection_stats() == {"exists": False}
    assert db.delete_document("doc")
    db.close()
    assert db.client.closed


def test_vector_db_initialization_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    db = _bare_db()
    db.config.docling.artifacts_path = str(tmp_path)
    model = SimpleNamespace(get_embedding_dimension=lambda: 2)
    monkeypatch.setattr(
        vector_db,
        "SentenceTransformer",
        lambda name, **kwargs: model,
    )
    db._setup_embedding_model()
    model.get_embedding_dimension = lambda: None
    with pytest.raises(RuntimeError, match="determine"):
        db._setup_embedding_model()
    model.get_embedding_dimension = lambda: 3
    with pytest.raises(RuntimeError, match="configured"):
        db._setup_embedding_model()

    db.config.database.deployment_mode = "local"
    monkeypatch.setattr(vector_db, "QdrantClient", lambda **kwargs: FakeClient())
    monkeypatch.setattr(db, "_ensure_collection", lambda: None)
    db._setup_qdrant_client()
    db.config.database.deployment_mode = "remote"
    db._setup_qdrant_client()


def test_query_commands_for_all_result_shapes(monkeypatch: pytest.MonkeyPatch):
    class DB:
        def __init__(self, exists: bool = True, results: list[dict[str, Any]] | None = None) -> None:
            self.exists = exists
            self.results = results or []

        def get_collection_stats(self) -> dict[str, Any]:
            return {"exists": self.exists, "name": "docs", "database_path": "memory"}

        def search_similar(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return self.results

    monkeypatch.setattr(query, "QdrantVectorDB", lambda: DB(False))
    assert CliRunner().invoke(query.search, ["needle"]).exit_code == 0
    monkeypatch.setattr(query, "QdrantVectorDB", lambda: DB(True))
    assert CliRunner().invoke(query.search, ["needle"]).exit_code == 0
    result = {
        "text": "x" * 100,
        "document_id": "doc",
        "chunk_index": 2,
        "similarity_score": 0.5,
        "has_images": True,
        "image_hashes": ["a", "b"],
    }
    monkeypatch.setattr(query, "QdrantVectorDB", lambda: DB(True, [result]))
    assert CliRunner().invoke(query.search, ["needle", "--document", "doc"]).exit_code == 0
    monkeypatch.setattr(query, "QdrantVectorDB", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert CliRunner().invoke(query.search, ["needle"]).exit_code == 0
    monkeypatch.setattr(query, "QdrantVectorDB", lambda: DB(True))
    assert CliRunner().invoke(query.stats).exit_code == 0
