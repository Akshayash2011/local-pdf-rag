"""Step 5: write rag/store.py until these pass.   pytest tests/test_5_store.py"""
import dataclasses

import pytest

from rag.chunker import Chunk
from rag.embeddings import FakeEmbedder
from rag.store import Hit, VectorStore, cosine

CATS = Chunk("cats purr", (1,))
DOGS = Chunk("dogs bark", (2,))
FISH = Chunk("fish swim", (3,))

VECTORS = {
    "cats purr": [1.0, 0.0],
    "dogs bark": [0.0, 1.0],
    "fish swim": [0.7, 0.7],
    "about cats": [1.0, 0.1],       # points almost the same way as "cats purr"
}


class RecordingEmbedder(FakeEmbedder):
    """A FakeEmbedder that remembers every call."""

    def __init__(self, vectors):
        super().__init__(vectors)
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return super().embed(texts)


@pytest.fixture
def store():
    s = VectorStore(RecordingEmbedder(VECTORS))
    s.add([CATS, DOGS, FISH])
    return s


# ---- cosine -----------------------------------------------------------------
def test_cosine_same_direction_is_one():
    assert cosine([1, 2], [2, 4]) == pytest.approx(1.0)


def test_cosine_right_angle_is_zero():
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)


def test_cosine_opposite_is_minus_one():
    assert cosine([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_cosine_with_a_zero_vector_is_zero():
    assert cosine([0, 0], [1, 1]) == 0.0


def test_cosine_different_lengths_raise_value_error():
    with pytest.raises(ValueError):
        cosine([1, 2], [1, 2, 3])


# ---- adding -----------------------------------------------------------------
def test_len_counts_chunks(store):
    assert len(store) == 3


def test_adding_again_appends(store):
    store.add([CATS])
    assert len(store) == 4


def test_adding_nothing_does_nothing_and_does_not_embed():
    embedder = RecordingEmbedder(VECTORS)
    s = VectorStore(embedder)
    s.add([])
    assert len(s) == 0
    assert embedder.calls == []


def test_add_embeds_all_chunk_texts_in_one_call():
    embedder = RecordingEmbedder(VECTORS)
    VectorStore(embedder).add([CATS, DOGS, FISH])
    assert embedder.calls == [["cats purr", "dogs bark", "fish swim"]]


# ---- searching --------------------------------------------------------------
def test_best_match_comes_first_with_score_and_chunk(store):
    hits = store.search("about cats", k=3)
    assert [h.chunk for h in hits] == [CATS, FISH, DOGS]
    assert hits[0].score > hits[1].score > hits[2].score
    assert isinstance(hits[0], Hit)


def test_k_limits_the_number_of_hits(store):
    assert len(store.search("about cats", k=2)) == 2


def test_min_score_drops_weak_hits(store):
    hits = store.search("about cats", k=3, min_score=0.5)
    assert [h.chunk for h in hits] == [CATS, FISH]          # dogs scores about 0.1


def test_nothing_good_enough_gives_an_empty_list(store):
    assert store.search("about cats", k=3, min_score=0.999999) == []


def test_empty_store_returns_nothing_without_embedding_the_question():
    embedder = RecordingEmbedder({})
    assert VectorStore(embedder).search("anything") == []
    assert embedder.calls == []


@pytest.mark.parametrize("k", [0, -1])
def test_bad_k_raises_value_error(store, k):
    with pytest.raises(ValueError):
        store.search("about cats", k=k)


def test_hit_is_immutable(store):
    hit = store.search("about cats", k=1)[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        hit.score = 0.0


# ---- saving and loading -------------------------------------------------------
def test_save_and_load_gives_the_same_results(store, tmp_path):
    path = tmp_path / "store.json"
    store.save(path)
    loaded = VectorStore.load(path, RecordingEmbedder(VECTORS))
    assert len(loaded) == 3
    assert loaded.search("about cats", k=3) == store.search("about cats", k=3)


def test_loading_does_not_re_embed_the_chunks(store, tmp_path):
    path = tmp_path / "store.json"
    store.save(path)
    embedder = RecordingEmbedder(VECTORS)
    VectorStore.load(path, embedder)
    assert embedder.calls == []


def test_load_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        VectorStore.load(tmp_path / "nope.json", RecordingEmbedder(VECTORS))


def test_load_garbage_raises_value_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("this is not a store")
    with pytest.raises(ValueError, match="not a valid store"):
        VectorStore.load(bad, RecordingEmbedder(VECTORS))