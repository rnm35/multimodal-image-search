# Labelled query set

`queries.jsonl`: 240 text queries for measuring search quality per kind of query, one JSON
object per line: `id`, `type` (`vague` or `specific`, 120 each), `tags` and `query`.

- **Vague** queries name a mood, an occasion, a use or a broad topic ("something cosy for a
  winter evening", "a cover photo for a cookbook", "the feeling of freedom"), including 20
  written as someone would talk to an assistant ("i miss the sea, show me something like
  home").
- **Specific** queries name what should be in the photo, often with a colour, a number, an
  action, a relation, a time, a viewpoint or an exclusion ("three dogs running on a beach",
  "a cat that is not black").
- **Tags** say what a query tests (`fine-grained`, `colour`, `count`, `negation`, `relation`,
  `conversational`, `use`, ...), so a method can be compared on, say, colour or negation
  queries alone.

How they were written: by hand, before looking at any search results for them, so the set
does not favour whatever the engine already finds. Open Images' label list was used only to
check that the things the specific queries name exist in the collection (each has at least
one word that labels photos in it). The wording is everyday English, not label names: 13
specific queries use a word the labels spell differently or not at all (motorbike for
"Motorcycle", bookshelf for "Bookcase", "asleep", "empty"), which is the gap between keyword
and vector search that the set should expose.

`rubric.md`: the relevance grades (0 not relevant, 1 partly, 2 relevant) and the rules for
applying them, sent unchanged to the judge model and followed by people labelling by hand.

How the set is used (Phase 5): each query's top 20 from every method compared is pooled,
every pooled photo is graded against the rubric by a vision model through the Message
Batches API, and at least 10% of the pairs are graded by hand to measure how far the model
agrees with a person (Cohen's kappa). Only a judge that clears the agreement bar is used.
