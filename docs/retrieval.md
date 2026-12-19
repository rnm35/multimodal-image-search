# Retrieval: indexes, hybrid search and re-ranking

How the index was chosen, and what labels and re-ranking add, each measured. Part of the
[project documentation](../README.md#documentation).

## Approximate search at 200,000 images

To choose an approximate index, I embedded the first
200,000 Open Images V7 training photos (198,151 after removing 1,829 flagged as unsafe and
20 duplicates). I then held out 5,000 of those photos as queries and added 5,000 COCO captions
as text queries. Exact search over the remaining 193,151 vectors gives the right answers. Each
FAISS index was swept over its main search setting:

![Recall@10 against latency for each index type](ann-200k.svg)

| Index (setting) | Recall@10 (all) | Photos | Captions | p50 latency | p99 latency | Size |
|---|---|---|---|---|---|---|
| Exact (`IndexFlatIP`) | 1.000 | 1.000 | 1.000 | 25.2 ms | 29.0 ms | 593 MB |
| **HNSW, M=32, efSearch=128** | **0.980** | 0.997 | 0.963 | **0.55 ms** | 0.83 ms | 646 MB |
| HNSW, M=32, efSearch=256 | 0.991 | 0.999 | 0.982 | 1.02 ms | 1.69 ms | 646 MB |
| HNSW, M=32, 8-bit vectors, efSearch=128 | 0.967 | 0.982 | 0.952 | 1.78 ms | 2.71 ms | 201 MB |
| IVF, 1024 lists, nprobe=64 | 0.974 | 0.994 | 0.955 | 1.71 ms | 2.39 ms | 598 MB |
| IVF-PQ, 96 bytes per vector, nprobe=128 | 0.614 | 0.670 | 0.558 | 1.90 ms | 2.30 ms | 24 MB |
| IVF-PQ + refinement on full vectors, nprobe=128 | 0.912 | 0.955 | 0.868 | 1.98 ms | 2.58 ms | 617 MB |

Latency is for one query at a time on 2 threads (about what Lambda gives a 3 GB function) on
a desktop CPU, not on Lambda. All settings, throughput, build and load times are in
[`eval/ann/train200k.json`](../eval/ann/train200k.json).

- **Chosen: HNSW with M=32 and efSearch=128.** It returns 98% of the exact top 10 about 46 times
  faster than exact search, and uses about 9% more memory.
- **Choose the setting for text queries.** Caption queries always score lower than photo
  queries. At the lowest setting, HNSW finds 93% for photos but 77% for captions. Text vectors
  sit away from the image vectors (the modality gap), so the graph's routes and the IVF
  clusters, built from images, fit them less well. efSearch=128 is the lowest setting at
  which captions pass 0.95.
- **Compression is a memory decision.** At 1.7M images, full-precision HNSW would need about
  5.6 GB (estimated; the 500k and 1M measurements below fit a straight line), more than this Lambda function's 3 GB. 8-bit HNSW would
  need about 1.7 GB, for 1.3 points of recall and about 3 times the latency. PQ at 96 bytes
  loses too much on its own, and refining on full vectors brings back the full-size memory.
  On Lambda at 200k ([serving](serving.md)) full-size HNSW fits easily, so it was the one deployed at that size.

**At 500,000 and 1,000,000 images** (the first 500,000 and 1,000,000 photos: 495,361 and
990,432 after removing images flagged as unsafe (4,496 and 9,096) and duplicates (143 and
472); 490,361 and 985,432 searched after holding out the same kinds of queries), the ranking
is unchanged ([`eval/ann/train500k.json`](../eval/ann/train500k.json),
[`eval/ann/train1m.json`](../eval/ann/train1m.json)):

| Index (setting) | Recall@10, 200k / 500k / 1M | Captions, 1M | p50 latency, 200k / 500k / 1M | Size, 1M |
|---|---|---|---|---|
| Exact (`IndexFlatIP`) | 1.000 / 1.000 / 1.000 | 1.000 | 25.2 / 58.8 / 100.2 ms | 3.03 GB |
| **HNSW, M=32, efSearch=128** | **0.980 / 0.973 / 0.967** | 0.940 | **0.55 / 0.57 / 0.57 ms** | 3.30 GB |
| HNSW, M=32, efSearch=256 | 0.991 / 0.987 / 0.983 | 0.970 | 1.02 / 1.04 / 1.00 ms | 3.30 GB |
| HNSW, M=32, 8-bit vectors, efSearch=128 | 0.967 / 0.959 / 0.951 | 0.928 | 1.78 / 1.88 / 1.89 ms | 1.03 GB |
| IVF, 1024 lists, nprobe=64 | 0.974 / 0.981 / 0.981 | 0.966 | 1.71 / 3.88 / 7.09 ms | 3.04 GB |
| IVF-PQ + refinement on full vectors, nprobe=128 | 0.912 / 0.879 / 0.847 | 0.781 | 1.98 / 4.60 / 8.57 ms | 3.13 GB |

- With 5 times the images, exact search takes 4 times as long, while HNSW stays at 0.57 ms
  and loses 1.3 points of recall: at 1M it is about 175 times faster than exact search.
  IVF with a fixed 1024 lists slows down in step with the data, as each list grows.
- Caption recall at efSearch=128 fell below the 0.95 bar at 1M (0.951 at 500k, 0.940 at 1M).
  efSearch=256 restores it (0.970) at about 1 ms, so it is the setting for a 1M collection.
  The 8-bit index needs the same change: captions 0.928 at efSearch=128, 0.955 at 256 (3.3 ms).
- Index size grows linearly (3.3 KB per image for full-size HNSW, 1.0 KB for 8-bit), which
  supports the 1.7M estimate above. With the model and runtime taking 0.86 GB, full-size HNSW
  would reach Lambda's 3 GB at roughly 550k images (estimated); at 1M (3.3 GB) it no longer
  fits, and the 8-bit index (1.0 GB) is the one to deploy.
- Assembling 1M (safety screen, duplicates, metadata, thumbnails and the HNSW build) took
  5.9 hours on the desktop; building the HNSW graph itself takes about 6 minutes (9 for
  8-bit).

Reproduce with `scripts/ann_bench.py` (results) and `scripts/ann_chart.py` (chart).

**Filters need their own treatment.** At efSearch=128, a colour filter starves the graph
search: with purple (1% of images) it found only 53% of the exact top 10. The index now
widens the search in proportion to the share the filter leaves (efSearch / share, up to
2048), or scans the allowed vectors exactly when that is cheaper (measured: one unit of
efSearch costs about as much as scanning 8 vectors). Over all 12 colours at 200k, recall@10
is 0.985 or better (1.000 for the four scanned colours), at 1.4-6.5 ms per query against
1.0-25.6 ms for exact filtered search.

## Hybrid search: labels and vectors

Open Images photos come with labels a person checked ("Dachshund", "Couch", "Vintage car").
`imgsearch labels join` indexes the labels marked present on each corpus photo in a SQLite
FTS5 table (`labels.sqlite`, Porter stemming), and a text search with `hybrid=true` ranks the
photos by BM25 over those labels as well as by vector similarity. It then merges the two top
100s by reciprocal rank fusion (each photo scores `weight / (60 + rank)` per list), which
needs no common scale between cosines and BM25 scores. Results carry their labels either way.

At 1M images: all 990,432 photos have at least one label (6.05M in all, 18,675 classes, about
6 per photo; 202 MB, built in 58 s from Google's 2.7 GB label file, streamed and filtered).

**Measuring it fairly.** Label-name queries scored against the same labels would make BM25
perfect by construction. The queries are Localized Narratives instead: one person's
description of one Open Images photo, written independently of the labels. 286,581 corpus
photos have one; 10,000 were drawn at random, each a known-item query (where does the
described photo land?). The label weight was chosen on half of them, and every number below
comes from the other half (5,010 queries; [`eval/hybrid/train1m.json`](../eval/hybrid/train1m.json),
`scripts/hybrid_eval.py`). Other photos that fit a description count as misses, which
understates every method alike, so the absolute numbers are low; the differences are the point.

| Text search at 1M images (5,010 held-out narratives) | Recall@1 | Recall@10 | MRR@100 |
|---|---|---|---|
| Vectors only (SigLIP 2, 8-bit HNSW, efSearch=256) | 0.067 | 0.174 | 0.101 |
| Labels only (BM25) | 0.016 | 0.045 | 0.026 |
| **Hybrid, label weight 0.75** | **0.072** | **0.187** | **0.110** |

- Hybrid lifts recall@10 by 1.2 points (7% relative; 95% bootstrap interval +0.8 to +1.7).
  The gain is the same for narratives that fit SigLIP's 64 tokens (0.181 to 0.194) and for
  the 8% it cuts short (0.095 to 0.107).
- The weight matters more than the method. At equal weights hybrid is worse than vectors
  alone (0.165), and at 1.5 it collapses (0.069): narratives are full of words like "see",
  "image" and "picture", which match rare labels ("See-through clothing", "Image scanner")
  that BM25 rewards. Removing that kind of noise is what query understanding (next) is for.
- Using labels only to reorder the vector top 100 does as well (0.186), so the gain comes
  from better ordering of photos the vectors already found, not from new ones.
- A word that labels many photos ("person": 47% of them) makes BM25 slow (0.4 s for one
  sentence) and says little. The search keeps the rarest words until together they label
  50,000 photos, which holds label search to 26 ms p50 and 41 ms p99 on this desktop.
- Example: "a dachshund on a sofa" with vectors alone returns dogs of other breeds; hybrid
  returns dachshunds, the third on a couch.
- On Lambda (router with two shards), label search took 3-30 ms p50 depending on the query
  (3.3 ms for the dachshund, 30 ms for a full narrative), and hybrid added 5-32 ms end to end
  to a text search that takes about 380 ms from the UK. The label index adds 202 MB to the
  router's image; the first load after deploying it took 61 s, as before (62-69 s).
- On short everyday queries it does not help (next section): labels name the subject but not
  the details, so "a red umbrella in the rain" pulls in black umbrellas. The web page leaves
  "match labels too" unticked; it is worth ticking for long, detailed descriptions.

## Judged queries: vague and specific searches

Known-item queries say whether one photo is found; most searches want a page of good results.
[`eval/queries`](../eval/queries) holds 240 queries written before looking at any results: 120
**vague** ("something cosy for a winter evening", "a cover photo for a cookbook", "i miss the
sea, show me something like home") and 120 **specific** ("three dogs running on a beach", "a
cat that is not black", "a grand piano on a stage"), each tagged with what it tests (colour,
count, negation, relation, fine-grained, conversational, ...). Each method's top 20 is pooled,
and every pooled photo is graded against a written rubric
([`rubric.md`](../eval/queries/rubric.md): 2 relevant, 1 partly, 0 not) by a vision model
through the Message Batches API ([`scripts/judge.py`](../scripts/judge.py)).

**Choosing the judge.** On 300 pooled pairs (150 vague, 150 specific) three Claude models
judged and I graded the same pairs by hand on a local page, without seeing their grades. I
then went through the pairs where any judge disagreed with me, with their reasons shown;
most changes fixed my own misreadings (a "beach with no people" that had a person on it, an
excluded black cat graded as partly relevant). Agreement with my grades, Cohen's kappa
(chance-corrected; 244 of 300 pairs were 2s, so raw agreement flatters):

| Judge | Cost, 300 pairs | Exact agreement, blind / after review | Kappa, blind / after review |
|---|---|---|---|
| Claude Haiku 5.5 | $0.010 | 80.7% / 93.3% | 0.40 / 0.79 |
| Claude Sonnet 5.5 | $0.20 | 82.3% / 95.7% | 0.45 / 0.86 |
| Claude Opus 5.5 | $0.37 | 82.3% / 95.7% | 0.42 / 0.85 |

The bar, set before the pilot, was kappa 0.6. All three clear it after the review, and the
judges agree with each other (0.68-0.74) more than with my first pass. Haiku is the cheapest
that clears it, about 20 times cheaper than Sonnet, so it judges the full set; its weak spot
is vague queries (kappa 0.75 against Sonnet's 0.87 after review). The first-pass numbers are
the lower bound: seeing the judges' reasons may have pulled some of my judgement calls toward
them. All 5,536 pooled pairs cost $0.19 (the rubric was read from the prompt cache on every
request; 55 output tokens per grade). Files: [`eval/judge`](../eval/judge).

**Results** ([`eval/queries/results.json`](../eval/queries/results.json),
`scripts/query_eval.py`). nDCG@10 uses the grade as gain, against the best photos any method
found; P@10 counts only 2s.

| 1M images, 240 judged queries | nDCG@10 all | vague | specific | P@10 all | vague | specific |
|---|---|---|---|---|---|---|
| Vectors only | 0.908 | 0.865 | 0.951 | 0.829 | 0.753 | 0.905 |
| Hybrid, label weight 0.75 | 0.894 | 0.864 | 0.923 | 0.806 | 0.752 | 0.860 |
| Hybrid, label weight 0.25 | 0.905 | 0.865 | 0.945 | 0.826 | 0.754 | 0.898 |
| Labels reorder the vector top 100, 0.25 | 0.904 | 0.865 | 0.942 | 0.825 | 0.753 | 0.897 |
| **Query understanding, Haiku 5.5, routed** | **0.928** | 0.897 | **0.959** | 0.853 | 0.792 | **0.915** |
| Query understanding, Sonnet 5.5, routed | 0.931 | 0.903 | 0.959 | 0.859 | 0.803 | 0.915 |
| Query understanding, Haiku 5.5, every query | 0.927 | 0.898 | 0.955 | 0.852 | 0.794 | 0.909 |
| BLIP ITM reorders the vector top 50 | 0.919 | 0.891 | 0.948 | 0.850 | 0.794 | 0.907 |
| BLIP ITM and vector orders fused | 0.923 | 0.889 | 0.957 | 0.852 | 0.784 | 0.919 |

All rows are scored on the same pool (every method's top 20), so they compare directly.

- Labels hurt specific queries at every weight (0.75: nDCG -0.027, 95% interval -0.039 to
  -0.016; worse on 37 queries, better on 14) and leave vague ones alone. The judge's reasons
  name the cause: a piano, but in a church, for "a grand piano on a stage"; an alley with no
  laundry for "a narrow alley with laundry hanging overhead". The worst-hit tags are
  fine-grained (P@10 -0.09) and relation (-0.08).
- With the Localized Narratives result above, the two evaluations agree on a rule: labels help
  long descriptions and hurt short precise queries. Search defaults to vectors alone.
- The weakest queries for every method above are conversational ones (P@10 0.45: "i need a
  picture of what being stressed at work feels like"), where the wording is about the person,
  not the photo. That is what [query understanding](llm-features.md) is for.
- Caveats: the grades are a model's, checked on a sample; photos no compared method returned
  are never judged, so nDCG is relative to the pool, not the whole collection.

## Re-ranking the top 50 with BLIP

SigLIP scores a photo and a query as two separate vectors, so details and relations must
survive one dot product. BLIP's image-text matching head (`Salesforce/blip-itm-base-coco`,
BSD-3) reads the query and the photo together with cross-attention and outputs the
probability that they match. That is far too slow to search a million photos, but it can
reorder a short list. `scripts/rerank_eval.py` scores each judged query's vector top 50 with
it and adds two methods to the judged pool: BLIP's order alone, and BLIP's order fused with
the vector order (reciprocal rank fusion, equal weights). Haiku graded the 2,051 new pairs
($0.07). Results are in the [judged queries table](#judged-queries-vague-and-specific-searches).

- Fused with the vector order, BLIP lifts nDCG@10 from 0.908 to 0.923 (+0.015, 95% interval
  +0.008 to +0.023; better on 81 queries, worse on 35) and P@10 from 0.829 to 0.852. Its gain
  is smaller than query understanding's (+0.020) but steadier: the interval is less than half
  as wide, and it improves specific queries too (P@10 0.905 to 0.919).
- BLIP alone helps vague queries more (P@10 0.753 to 0.794) but loses fine-grained ones (0.96
  to 0.87; species, breeds and models, 14 queries). Fusing keeps most of the vectors'
  precision there (0.91).
- Relation queries do not improve (P@10 0.91 to 0.92 fused), against the expectation that
  cross-attention would read "on", "under" and "behind" better.
- The two methods fix different queries. Re-ranking cannot change which 50 photos come back,
  so it does nothing for negation ("a cat that is not black" stays at nDCG 0), which only
  query understanding's exclusions fix; on queries about a use it does no harm (P@10 0.69 to
  0.72), where the rewrite hurts.
- **Cost: 18 s per query** (17.9 s p50, 19.3 s p95) for 50 pairs on this PC's CPU in
  PyTorch, about 0.36 s per pair. That rules it out for live search on Lambda as it stands;
  it would need a GPU, an ONNX export with the photo side cached per image, or a shorter list.
  It is an offline measurement of what a cross-encoder adds, and search does not use it.
