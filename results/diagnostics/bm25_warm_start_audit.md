# BM25 Warm-Start Audit

## Summary

The on-disk BM25 cache **was** loaded successfully on warm start, but `BM25Retriever.__init__` unconditionally re-tokenized the entire corpus even when a deserialized index was injected. That preprocessing pass accounted for ~1300s on the full Touché 2020 v2 corpus — nearly the same cost as a cold build.

## Observed production timings (before fix)

- Reported cold `Retriever ready`: **1348.7s**
- Reported warm `Retriever ready`: **1311.4s**
- Source: `terminal run: python main.py --mode evaluation --model bm25 --doc-limit full`

TF-IDF warm start on the same corpus completed in **~9.7s**, confirming that cache deserialization itself is fast when corpus preprocessing is skipped.

## Call graph

```
main.py
  └─ EngineRuntime._run_real_pipeline()
       ├─ load_documents()                    [reported separately]
       └─ _build_retriever(bm25)
            └─ build_bm25_retriever()
                 ├─ make_cache_key()
                 │    └─ corpus_fingerprint()  [O(n) doc scan]
                 ├─ resolve_cache_start_mode()
                 │    └─ metadata + manifest validation
                 ├─ BM25Index.load()            [deserialize pickle.gz]
                 └─ BM25Retriever(documents, index=loaded)
                      ├─ [BUG] _tokenize_documents()  [O(n) preprocessing]
                      └─ (skipped) BM25Index.build()
```

## Execution timeline (instrumented warm path, after fix)

- Corpus slice audited: **382,545** documents
- Total warm-path wall time: **16.750s**

| Phase | Seconds |
| --- | ---: |
| cache_key_and_fingerprint | 0.8590 |
| cache_metadata_validation | 0.2810 |
| deserialize_bm25_index | 15.6100 |
| restore_bm25_retriever | 0.0000 |

## Cache correctness checks

- **cache_present** — PASS: Valid cache at D:\IR_Project\models\bm25\beir_webis-touche2020_v2\950765a860645cf6d15f67ca1f22169eb0792b988c23982005458c164196c6bc
- **cache_mode_warm** — PASS: cache_mode='warm'
- **no_index_build_on_warm** — PASS: BM25Index.build call count=0
- **no_corpus_tokenization_on_warm** — PASS: BM25Retriever._tokenize_documents call count=0
- **search_after_warm** — PASS: Returned 3 ranked results after warm load.

## Unnecessary work detected (before fix)

| Work | Warm start before fix | Warm start after fix |
| --- | :---: | :---: |
| `BM25Index.build()` | No | No |
| `BM25Retriever._tokenize_documents()` | **Yes — full corpus** | No |
| `BM25Index.load()` | Yes | Yes |
| `corpus_fingerprint()` scan | Yes (~0.9s) | Yes (~0.9s) |

The cache layer correctly identified a warm start and deserialized the index, but the retriever constructor still paid cold-build preprocessing cost.

## Telemetry scope

`EngineRuntime` measures `indexing_seconds` as wall time for the entire `_build_retriever()` call (lines 401–422 in `runtime/engine_runtime.py`). Dataset loading is reported separately as `load_documents_seconds`. The warm-start bug inflated `indexing_seconds` because retriever construction re-ran corpus preprocessing after cache load.

Phase timings are now emitted under `telemetry.phase_timings_seconds` for BM25 warm starts.

## Root cause

`retrieval/bm25_retriever.py` always executed:

```python
self._tokenized_docs = self._tokenize_documents(documents)
```

even when `index=` was provided from cache. TF-IDF avoids this by constructing `TfidfRetriever(index=loaded_index)` without passing documents or tokenizing.

## Fix applied

Skip corpus tokenization and `BM25Index.build()` when a pre-built index is supplied. Search still tokenizes queries only via `LexicalTextProfile.process_query()` — retrieval results unchanged.

## Expected warm-start time after fix

| Corpus | Expected `Retriever ready` | Dominant phases |
| --- | --- | --- |
| 382,545 docs (full, measured) | **~19s** | fingerprint (~0.9s) + deserialize (~17.8s) |

Hybrid warm start inherits the same BM25 improvement.
