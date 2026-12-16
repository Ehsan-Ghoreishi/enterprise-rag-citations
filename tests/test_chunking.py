from ragcite.chunking import chunk_document, window_starts


def test_short_document_stays_whole():
    c = chunk_document("d1", "Title", "a b c", 100)
    assert len(c) == 1 and c[0]["text"] == "Title\na b c" and c[0]["chunk_id"] == "d1#0"


def test_windows_cover_text_overlap_and_end_exactly():
    words = [f"w{i}" for i in range(1000)]
    cs = chunk_document("d", "", " ".join(words), 100, overlap=0.2)
    assert all(len(c["text"].split()) <= 100 for c in cs)
    assert cs[0]["text"].split()[0] == "w0" and cs[-1]["text"].split()[-1] == "w999"
    assert cs[0]["text"].split()[80] == cs[1]["text"].split()[0]           # stride 80 = 20% overlap
    covered = {w for c in cs for w in c["text"].split()}
    assert covered == set(words)
    assert [c["n"] for c in cs] == list(range(len(cs)))


def test_window_starts_edge_cases():
    assert window_starts(0, 100) == [0] and window_starts(100, 100) == [0]
    assert window_starts(101, 100)[-1] == 1 and len(set(window_starts(500, 100))) == len(window_starts(500, 100))
