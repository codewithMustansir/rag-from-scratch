#this file contains unit tests for the core functionality of the chunker and retriever modules.
import numpy as np
import pytest
from src.chunker import chunk_documents
from src.retriever import retrieve

#test to verify that the chunker correctly splits documents into chunks with the specified overlap and assigns unique chunk IDs.
def test_chunker_overlap_and_ids():
    chunks = chunk_documents([{"source":"note.md","text":"abcdefghij"}], chunk_size=6, overlap=2)
    assert [c["chunk_id"] for c in chunks] == ["note_000", "note_001"]
    assert chunks[0]["text"] == "abcdef"
    assert chunks[1]["text"] == "efghij"
#test to verify that the chunker raises a ValueError when the overlap is greater than or equal to the chunk size.
def test_chunker_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_documents([{"source":"x.txt","text":"hello"}], 5, 5)
#test to verify that the retriever correctly orders chunks by similarity and filters out those below the minimum score threshold.
def test_retriever_orders_by_similarity_and_filters():
    chunks = [{"source":"a","chunk_id":"a0","text":"a"},
              {"source":"b","chunk_id":"b0","text":"b"}]
    vectors = np.array([[1.,0.],[0.,1.]], dtype=np.float32)
    result = retrieve(np.array([1.,0.]), chunks, vectors, top_k=2, min_score=.2)
    assert result[0]["source"] == "a"
    assert len(result) == 1
