# The collection: updates, categories, gallery and captions

Adding and removing photos, and the features computed over the whole collection. Part of the
[project documentation](../README.md#documentation).

## Updating the collection

```bash
uv run imgsearch ingest more/photos/         # add: published as a new index version
uv run imgsearch remove 1042 1043            # remove: index first, then metadata and thumbnails
uv run imgsearch index build --kind hnsw     # rebuild as HNSW (M=32, efSearch=128 by default)
uv run imgsearch index list                  # versions, * = active
uv run imgsearch index rollback              # back to the previously active version
```

An HNSW graph takes new images without a rebuild. FAISS cannot delete from a graph, so
removed images are tombstones that the search skips. Removed ids are never reused, so a stale
index entry or thumbnail can never show a different picture. At 200k images
([`eval/ann/updates-200k.json`](../eval/ann/updates-200k.json), `scripts/update_bench.py`):

- **Adding** 39,531 images (20%) to a graph built from the other 80% took 0.45 s per 1,000,
  and recall@10 was the same as a graph built in one go (0.980).
- **Removing** keeps recall (the search widens to make up for tombstones) but costs latency:
  1.12 ms with 5% removed, 1.28 ms with 30%, 1.55 ms with 50%, against 0.71-0.95 ms after a
  rebuild. Removal therefore rebuilds the graph once 30% of it is tombstones (about a minute
  at 200k).
- **Switching versions** in the running service took 0.4 s at 200k (load, id check and
  colour filter, files already in the OS cache); the check for a new version takes 0.3 ms.

## Categories, gallery, collection stats and captions

These port the MSc's other features to the 1M-image collection.

**Zero-shot categories.** The MSc's 21 categories ("dog", "food", "sunset" and so on) are
text prompts ("a photo of a dog."). Every image is scored against them from the vectors
already in the index, so no image is read again: 990,432 images take 6.0 s, and the scores
are a 42 MB file. A photo is in every category whose score clears that category's
threshold, so it can be in several or in none. The MSc version took a softmax over a fixed
list, which always picked exactly one. Categories work as a filter on any search (on their
own or with a colour, inside the index search, on each shard), as a browse, and as labels on
every result.

SigLIP's own sigmoid calibration can't set the thresholds: a short prompt scores far below
the captions the model was trained on. The thresholds are measured instead, against Open
Images' human-verified labels for our own photos (`scripts/category_eval.py`). It streams
the 2.7 GB label file and keeps the rows for our photos and the classes behind each
category. Each threshold is set on half of the labelled photos and tested on the other half.
These labels are verified, not exhaustive: a class was checked mostly where a model had
suggested it, so up to 96% of the checked photos are positives and the negatives are hard
ones. On such a set the threshold with the best F1 is "label everything". So each threshold
maximises recall minus false-positive rate instead, which doesn't depend on how many
positives there are. Results on the held-out half (`eval/categories/train1m.json`):

| Category | Average precision | Recall | False positives | Share of the 1M | Labelled photos (positive) |
|---|---|---|---|---|---|
| cat | 0.984 | 0.92 | 0.09 | 0.8% | 11,453 (70%) |
| person | 0.984 | 0.79 | 0.43 | 46.4% | 479,034 (96%) |
| bird | 0.978 | 0.85 | 0.12 | 2.2% | 25,843 (80%) |
| dog | 0.973 | 0.89 | 0.08 | 1.4% | 21,381 (62%) |
| city | 0.965 | 0.91 | 0.28 | 20.7% | 656 (76%) |
| food | 0.958 | 0.71 | 0.16 | 4.6% | 61,808 (80%) |
| ocean | 0.958 | 0.73 | 0.22 | 4.0% | 1,547 (84%) |
| sunset | 0.958 | 0.87 | 0.09 | 1.1% | 605 (50%) |
| animal | 0.953 | 0.78 | 0.36 | 7.8% | 83,024 (86%) |
| vehicle | 0.943 | 0.65 | 0.25 | 11.7% | 155,317 (85%) |
| nature | 0.940 | 0.78 | 0.35 | 28.5% | 615 (86%) |
| technology | 0.919 | 0.58 | 0.11 | 7.0% | 1,351 (71%) |
| landscape | 0.904 | 0.57 | 0.15 | 13.4% | 759 (72%) |
| sports | 0.898 | 0.73 | 0.11 | 6.3% | 857 (51%) |
| mountain | 0.889 | 0.84 | 0.21 | 8.6% | 57,105 (48%) |
| car | 0.887 | 0.59 | 0.19 | 4.5% | 85,033 (73%) |
| flower | 0.887 | 0.60 | 0.13 | 3.3% | 73,152 (64%) |
| portrait | 0.863 | 0.54 | 0.18 | 2.5% | 971 (72%) |
| tree | 0.853 | 0.67 | 0.44 | 22.8% | 257,428 (77%) |
| art | 0.849 | 0.60 | 0.19 | 17.5% | 43,718 (62%) |
| building | 0.837 | 0.52 | 0.31 | 8.5% | 157,763 (74%) |

- Ranking is strong: average precision is 0.84-0.98, so browsing a category shows the right
  photos first. Where most labelled photos are positives it is flattered ("person", 96%);
  the categories with more negatives, such as dog (62%) and cat (70%), still reach 0.97-0.98.
- As a yes/no filter, specific subjects work well. Dog, cat, bird and sunset reach 85-92%
  recall with 8-12% false positives, against negatives that someone had to rule out by
  hand.
- Broad ones (person, tree, building, nature) are weaker, because they are in the
  background of so many photos. "Person" claims 46% of the collection.
- Averaging four wordings per prompt changed nothing (mean average precision 0.9229 against
  0.9232), so each category keeps one prompt.

**Gallery.** Every image in id order, a page at a time, with optional colour, category and
licence filters. Paging uses a cursor (the last id seen), not an offset, so a page deep in
the collection costs the same as the first. At 1M images (local, median of 20):

| Gallery page (24 images) | First page | After id 900,000 |
|---|---|---|
| no filter | 0.96 ms | 0.96 ms |
| category "dog" (14k images) | 2.2 ms | 2.2 ms |
| category "person" (461k images) | 5.8 ms | 5.2 ms |
| colour red and category dog | 2.9 ms | 2.9 ms |
| licence | 0.45 ms | 0.44 ms |

**Collection stats.** Counts by category, colour, licence and shape, and what the bulk build
kept and dropped (1,000,000 chosen, 9,096 dropped as unsafe, 472 as duplicates). Counting a
million rows takes seconds, so `imgsearch stats build` works the figures out once and saves
them with the corpus. The service checks that they still describe the images, and counts
them afresh (on first request, not at start-up) if not.

**Captions.** BLIP base (the MSc's model) describes an uploaded photo in a sentence, on
demand. The MSc captioned whole batches; here nothing is captioned in advance. BLIP runs on
ONNX Runtime in a service of its own (on Lambda, a separate function the API invokes), so
the search image and its start-up stay as they were. The export splits BLIP in two. One graph
runs the vision transformer once and projects its 577 image tokens into every decoder layer's
keys and values. The other takes the caption so far and returns the next token. Without the
split, every decoding step re-projected the image for every beam (about 0.5 s a step for
5 beams). Greedy decoding and the MSc's 5-beam search are reimplemented in NumPy, following
Hugging Face's `generate`. On 100 COCO photos the captions are token-for-token identical to
the PyTorch model's, for both. With Hugging Face's own resizing instead of Pillow's, 98 of 100
5-beam captions stay the same.

| Caption one photo (local CPU, median of 20 COCO photos) | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| greedy | 1.34 s | 0.79 s | 0.63 s |
| 3 beams | 1.58 s | 0.94 s | 0.81 s |
| 5 beams (the MSc's setting) | 2.01 s | 1.32 s | 0.95 s |
| PyTorch with its key-value cache, 5 beams / greedy (the MSc's code path) | | 1.93 s / 1.02 s | |

The image half costs 0.4-1.0 s whatever the decoding. The service loads in under a second
and peaks at 2.1 GB. The BLIP weights, as published, are a pickled PyTorch checkpoint: the
export pins its revision and SHA-256 and reads it with `torch.load(weights_only=True)`, which
refuses anything but tensors.

On Lambda (3 GB, about 1.7 vCPUs), a warm 5-beam caption takes 2.4-2.6 s in the function
(image 1.1 s, decoding 1.3-1.6 s) and 2.8-3.2 s through the public URL. A cold caption
function started in 6.2 s and answered the first caption in 9.7 s end to end, once Lambda had
cached the image. The first starts after a deploy are slower: reading the 900 MB of weights
from an image Lambda has not cached yet took 38 s and more. So the caption function may run
for 120 s and the API waits up to 110 s for it, without retrying: a retry would start a
second cold load.

A category-filtered search at 1M takes 12-20 ms in the index, against 6 ms unfiltered: a
filter that leaves 1-50% of the images costs the graph search more, as with colours. Building
each category's filter once at load, instead of per query, saves 3-5 ms of that.
