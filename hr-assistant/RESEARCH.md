# Research note (one page)

## What I studied
RAG (retrieval-augmented generation) architecture, mainly chunking and retrieval.
Source: https://www.youtube.com/watch?v=f9uAG3AQGWM

What I noted: understand the data before picking a chunking strategy. Chunks that are too small lose context,
chunks that are too big dilute the meaning (a common range is about 200-800 tokens).

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem |
| --- | --- | --- | --- |
| By section heading | One chunk per `###` section | Section number comes for free | A whole section is too long for a short answer |
| Fixed size with overlap (not tested) | Every N words | Text without headings | Can cut tables and mix two sections |
| Section, then sentence / table row | Split each section into small units | Short, exact answers | A sentence can lose its context |

**I chose:** section, then sentence / table row. **Because:** each unit keeps its section number and title.
Table rows keep their column names. Appendices and worked examples are left out. Single sentences are small, so the
model gets the whole section to keep the context.

## 2. Retrieval: how I find the right section

Measured on my 24 questions (18 covered, 6 not covered). Model: all-MiniLM-L6-v2.

| Option | Right fact | Right section | Good for | Problem |
| --- | --- | --- | --- | --- |
| Keyword (BM25) | 13/18 | 15/18 | Numbers, grades (G2) | Misses different wording |
| Vector (embeddings) | 16/18 | 18/18 | Same meaning, other words | Can pick a similar sentence |
| Hybrid (0.5 + 0.5) | 17/18 | 18/18 | Both | Thresholds need tuning |

**I chose:** hybrid. **Because:** it had the best results here. The top 4 sections go to a chat model.
The table above is for search without a model; llama3.2 results are in section 4.

## 3. Stopping made-up answers

The model is told to answer only from the sections sent, and to return no section if they do not answer. The code
then refuses a section it did not send, a number that is not in those sections (or a checked calculation), and a
grade the handbook never mentions. Appendix A is never sent. The model can still misread a rule.

Without a model, the search answers only if similarity (cosine) is at least 0.30, and either the section has at
least half of the question's important words or similarity is at least 0.65. A question with a word the handbook
never uses needs at least 0.60. I tuned these on my test questions, so they may not hold for unseen ones.

## 4. My test set and my accuracy

`tests/my_questions.json` (24, used for tuning) and `tests/holdout_questions.json` (10). Run `python tests/evaluate.py`.

| Measure (hybrid) | Tuning set | Second set |
| --- | --- | --- |
| Right fact | 17/18 | 6/6 |
| Right section | 18/18 | 6/6 |
| Not covered: said "ask HR" | 6/6 | 4/4 |
| Covered, but said "ask HR" by mistake | 0/18 | 0/6 |

These are optimistic: I changed rules while looking at the results, so neither set is truly unseen.

With llama3.2 (run on my laptop): tuning set 17/18 right fact, 17/18 right section, 6/6 refused, 1 wrong refusal.
Second set: 6/6, 6/6, 4/4, 0. The miss: "paternity leave for new dads" was refused.

**Wrong without a model:** "How many weeks of maternity leave?" picks the third-child sentence (12 weeks), not the main rule.

**What I would try next:** write fresh unseen questions, and return the main rule together with its exception.
