# Retrieval benchmark: Vector Only vs Hybrid Rerank

75 questions | 89 indexed chunks | candidate_k=6 | relevance = expected source + >= 2 expected keywords in the chunk

| Strategy | Hit@1 | Hit@3 | MRR | Top-1 source accuracy |
| --- | --- | --- | --- | --- |
| Vector Only | 0.87 | 0.97 | 0.920 | 1.00 |
| Hybrid Rerank | 0.96 | 1.00 | 0.976 | 1.00 |

By question wording (`direct` reuses the document's terms, `paraphrase` avoids them):

| Wording | Questions | Strategy | Hit@1 | Hit@3 | MRR |
| --- | --- | --- | --- | --- | --- |
| direct | 38 | Vector Only | 0.89 | 1.00 | 0.939 |
| direct | 38 | Hybrid Rerank | 0.97 | 1.00 | 0.982 |
| paraphrase | 37 | Vector Only | 0.84 | 0.95 | 0.901 |
| paraphrase | 37 | Hybrid Rerank | 0.95 | 1.00 | 0.968 |

First relevant rank per question (lower is better, `-` = not in candidates):

| ID | Category | Vector | Rerank | Change |
| --- | --- | --- | --- | --- |
| q1 | factual | 1 | 1 | 0 |
| q2 | factual | 1 | 1 | 0 |
| q3 | conceptual | 1 | 1 | 0 |
| q4 | multi_part | 1 | 1 | 0 |
| q5 | factual | 1 | 1 | 0 |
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
| q17 | conceptual | 1 | 1 | 0 |
| q18 | factual | 1 | 1 | 0 |
| q19 | factual | 1 | 1 | 0 |
| q20 | conceptual | 1 | 1 | 0 |
| q21 | factual | 1 | 1 | 0 |
| q22 | factual | 1 | 1 | 0 |
| q23 | factual | 1 | 1 | 0 |
| q24 | conceptual | 2 | 1 | +1 |
| q25 | conceptual | 1 | 1 | 0 |
| q26 | factual | 1 | 1 | 0 |
| q27 | factual | 1 | 1 | 0 |
| q28 | conceptual | 1 | 1 | 0 |
| q29 | factual | 1 | 1 | 0 |
| q30 | factual | 1 | 1 | 0 |
| q31 | conceptual | 1 | 1 | 0 |
| q32 | factual | 1 | 1 | 0 |
| q33 | factual | 1 | 1 | 0 |
| q34 | factual | 1 | 1 | 0 |
| q35 | factual | 1 | 1 | 0 |
| q36 | conceptual | 1 | 1 | 0 |
| q37 | multi_part | 3 | 1 | +2 |
| q38 | conceptual | 1 | 1 | 0 |
| q39 | multi_part | 1 | 1 | 0 |
| q40 | multi_part | 1 | 1 | 0 |
| q41 | factual | 1 | 1 | 0 |
| q42 | factual | 2 | 1 | +1 |
| q43 | conceptual | 1 | 1 | 0 |
| q44 | factual | 1 | 1 | 0 |
| q45 | conceptual | 2 | 1 | +1 |
| q46 | multi_part | 1 | 1 | 0 |
| q47 | factual | 1 | 1 | 0 |
| q48 | conceptual | 1 | 1 | 0 |
| q49 | factual | 1 | 1 | 0 |
| q50 | factual | 1 | 1 | 0 |
| q51 | conceptual | 1 | 3 | -2 |
| q52 | conceptual | 1 | 1 | 0 |
| q53 | multi_part | 1 | 1 | 0 |
| q54 | multi_part | 2 | 1 | +1 |
| q55 | multi_part | 1 | 1 | 0 |
| q56 | conceptual | 1 | 1 | 0 |
| q57 | conceptual | 1 | 1 | 0 |
| q58 | factual | 1 | 1 | 0 |
| q59 | factual | 1 | 1 | 0 |
| q60 | factual | 1 | 1 | 0 |
| q61 | multi_part | 1 | 1 | 0 |
| q62 | factual | 1 | 1 | 0 |
| q63 | conceptual | 1 | 1 | 0 |
| q64 | factual | 3 | 1 | +2 |
| q65 | factual | 1 | 1 | 0 |
| q66 | multi_part | 1 | 1 | 0 |
| q67 | factual | 1 | 1 | 0 |
| q68 | factual | 4 | 1 | +3 |
| q69 | conceptual | 1 | 1 | 0 |
| q70 | conceptual | 1 | 2 | -1 |
| q71 | conceptual | 1 | 1 | 0 |
| q72 | factual | 1 | 1 | 0 |
| q73 | factual | 1 | 1 | 0 |
| q74 | factual | 4 | 1 | +3 |
| q75 | factual | 1 | 1 | 0 |
