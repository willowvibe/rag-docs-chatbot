# Retrieval and faithfulness eval

Corpus: 386 chunks across the golden files (nist-sp-800-63-4.pdf: 155; nist-sp-800-63b.pdf: 231) · k = 5 · retrieval: vector · reranker: none · answer model: `command-a-03-2025` · questions: 48 (40 answerable, 8 unanswerable)

| Metric | Value | Basis |
|---|---|---|
| Evidence hit@5 | **87.5%** | any passage containing the evidence phrase |
| Evidence MRR | **0.713** | any passage containing the evidence phrase |
| Citation contains evidence | **82.5%** | any cited passage containing the evidence phrase |
| Retrieval hit@5 | **90.0%** | (strict: exact gold page) |
| MRR | **0.719** | (strict: exact gold page) |
| Citation points at the gold page | **82.5%** | (strict: exact gold page) |
| Faithfulness (LLM judge, 0–1) | **1.00** | LLM judge |
| Judge replies unparsed | 0 | judge parse status |
| Refusal accuracy | **100.0%** | unanswerable questions refused (8 questions) |
| False refusal rate | **2.5%** | answerable questions refused (40 questions) |

Evidence metrics count any retrieved or cited passage that contains the question's evidence phrase; the page-based metrics — Retrieval hit@5 (strict: exact gold page), MRR (strict: exact gold page), and Citation points at the gold page (strict: exact gold page) — only credit the exact gold page. Retrieval, grounding, and faithfulness metrics are computed over the 40 answerable question(s) only.

## Per question

| id | in top-k | rank | gold page cited | faithfulness | evidence in top-k | evidence rank | evidence cited | expect refusal | refused |
|---|---|---|---|---|---|---|---|---|---|
| q01 | yes | 2 | yes | 1.00 | yes | 2 | yes | no | no |
| q02 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q03 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q04 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q05 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q06 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q07 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q08 | yes | 1 | yes | 1.00 | yes | 3 | yes | no | no |
| q09 | yes | 3 | yes | 1.00 | yes | 4 | yes | no | no |
| q10 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q11 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q12 | yes | 2 | yes | 1.00 | yes | 2 | yes | no | no |
| q13 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q14 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q15 | yes | 3 | yes | 1.00 | yes | 3 | yes | no | no |
| q16 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q17 | yes | 2 | yes | 1.00 | yes | 2 | yes | no | no |
| q18 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q19 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q20 | yes | 3 | no | 1.00 | yes | 3 | no | no | no |
| q21 | yes | 2 | no | 1.00 | yes | 2 | no | no | no |
| q22 | yes | 2 | yes | 1.00 | yes | 1 | yes | no | no |
| q23 | yes | 2 | yes | 1.00 | yes | 1 | yes | no | no |
| q24 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q25 | yes | 2 | no | 1.00 | no | - | no | no | no |
| q26 | yes | 4 | yes | 1.00 | yes | 4 | yes | no | no |
| q27 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q28 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q29 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q30 | yes | 2 | yes | 1.00 | yes | 2 | yes | no | no |
| q31 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q32 | no | - | no | 1.00 | no | - | no | no | yes |
| q33 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q34 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q35 | no | - | no | 1.00 | no | - | no | no | no |
| q36 | yes | 2 | yes | 1.00 | yes | 2 | yes | no | no |
| q37 | no | - | no | 1.00 | no | - | no | no | no |
| q38 | no | - | no | 1.00 | no | - | no | no | no |
| q39 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q40 | yes | 1 | yes | 1.00 | yes | 1 | yes | no | no |
| q41 | - | - | - | - | - | - | - | yes | yes |
| q42 | - | - | - | - | - | - | - | yes | yes |
| q43 | - | - | - | - | - | - | - | yes | yes |
| q44 | - | - | - | - | - | - | - | yes | yes |
| q45 | - | - | - | - | - | - | - | yes | yes |
| q46 | - | - | - | - | - | - | - | yes | yes |
| q47 | - | - | - | - | - | - | - | yes | yes |
| q48 | - | - | - | - | - | - | - | yes | yes |

Reproduce with `make eval` (needs `OLLAMA_API_KEY`, or `OPENROUTER_API_KEY` with LLM_PROVIDER=openrouter, or `COHERE_API_KEY` with LLM_PROVIDER=cohere, or `ANTHROPIC_API_KEY` with LLM_PROVIDER=anthropic, plus an ingested corpus).
