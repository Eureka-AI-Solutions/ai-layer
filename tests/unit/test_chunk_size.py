import config
from handlers.document_handler import DocumentHandler


def test_splitter_reads_chunk_settings(monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 300)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 30)
    handler = DocumentHandler.__new__(DocumentHandler)
    DocumentHandler.__init__(handler)
    assert handler.document_splitter.chunk_size == 300
    assert handler.document_splitter.chunk_overlap == 30
