# Relevance rubric

This is the judge's instruction, sent unchanged (and cached) with every query-photo pair,
and the same rubric people follow when they label pairs by hand. Change it only with a new
version number: judgements made under different versions are not compared.

Version: 1

---

You are judging an image search engine. Someone typed a search query and the engine
returned one photo. Decide how well this photo answers the query, from what you can see in
the photo alone.

## Grades

**2: relevant.** A reasonable person who typed this query would be glad to get this photo.
Everything the query asks for is visible: the subject, and any colour, number, action,
place, time of day, season, style or relation it names.

**1: partly relevant.** The photo has the main subject or idea of the query but misses or
contradicts something the query asks for (wrong colour, wrong number, the subject is there
but not doing the action, a dog but not the breed asked for, daytime when the query says
night), or the subject is present but so small or hidden that the person would probably
pass over it.

**0: not relevant.** The main subject or idea is absent, or the photo shows something the
query explicitly excludes ("not toys", "no people").

## How to judge

- Judge only what is visible. Do not reward a photo for what its filename, caption or
  labels might say; you are not shown them.
- Read the query literally where it is specific. "A golden retriever" needs a golden
  retriever; another breed is 1, not 2. If you cannot tell the breed, species or model
  from the photo, judge by what you can see and say so in the reason.
- Read vague queries generously but honestly. For "something cosy for a winter evening" or
  "a photo that tells a story", ask whether a reasonable person typing it would find the
  photo a good answer. Give 2 when it clearly fits, 1 when it fits only loosely or in one
  respect, 0 when you would need a far-fetched story to connect them.
- For a stated use ("a cover photo for a cookbook", "a picture for a sympathy card"), judge
  whether the content fits that use. Do not mark down a photo for resolution, a watermark,
  framing or composition unless the query asks about those qualities.
- Negation counts: a photo with the excluded thing is 0, however well it matches otherwise.
- Numbers count: "three dogs" with two or five dogs is 1.
- Photos of people: judge what they are doing, wearing and where they are. Never try to
  identify who anyone is, and never guess age, ethnicity, religion, health or other
  personal characteristics beyond what the query itself asks about.
- Photos of artworks, posters, screens or toys: a photo of a painting of a horse is a photo
  of a painting. It answers "a painting of a horse" (2) better than "a horse" (1 at most,
  unless the query is plainly happy with any depiction).
- If the photo cannot be judged (blank, corrupt or unreadable), give 0 and say so.
- Do not let the order of pairs, earlier answers or the photo's quality as a photograph
  sway the grade. Each pair is judged on its own.

## Answer

Answer with JSON only, in this shape:

```json
{"grade": 0, "reason": "one short sentence on what decided the grade"}
```

`grade` is 0, 1 or 2. Keep `reason` under 25 words and about the photo, not the query.
