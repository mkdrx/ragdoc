# Retrieval benchmark: Vector Only vs Hybrid Rerank

16 questions | 230 indexed chunks | candidate_k=6 | relevance = expected source + >= 2 expected keywords in the chunk

| Strategy | Hit@1 | Hit@3 | MRR | Top-1 source accuracy |
| --- | --- | --- | --- | --- |
| Vector Only | 0.88 | 1.00 | 0.927 | 1.00 |
| Hybrid Rerank | 0.81 | 1.00 | 0.896 | 1.00 |

First relevant rank per question (lower is better, `-` = not in candidates):

| ID | Category | Vector | Rerank | Change |
| --- | --- | --- | --- | --- |
| q1 | factual | 1 | 2 | -1 |
| q2 | factual | 1 | 1 | 0 |
| q3 | multi_part | 1 | 2 | -1 |
| q4 | multi_part | 1 | 1 | 0 |
| q5 | conceptual | 1 | 1 | 0 |
| q6 | factual | 2 | 1 | +1 |
| q7 | factual | 1 | 1 | 0 |
| q8 | multi_part | 1 | 1 | 0 |
| q9 | multi_part | 1 | 1 | 0 |
| q10 | conceptual | 1 | 1 | 0 |
| q11 | factual | 1 | 1 | 0 |
| q12 | factual | 1 | 1 | 0 |
| q13 | multi_part | 1 | 1 | 0 |
| q14 | factual | 1 | 1 | 0 |
| q15 | multi_part | 1 | 1 | 0 |
| q16 | conceptual | 3 | 3 | 0 |
