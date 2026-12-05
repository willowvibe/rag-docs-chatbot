# Retrieval and faithfulness eval

Corpus: 386 chunks across the golden files (nist-sp-800-63-4.pdf: 155; nist-sp-800-63b.pdf: 231) · k = 5 · retrieval: vector · reranker: none · answer model: `qwen3.5:4b` · questions: 48 (40 answerable + 8 unanswerable)

| Metric | Value | Basis |
|---|---|---|
| Evidence hit@5 | **87.5%** | any passage containing the evidence phrase |
| Evidence MRR | **0.713** | any passage containing the evidence phrase |
| Citation contains evidence | **80.0%** | any cited passage containing the evidence phrase |
| Retrieval hit@5 | **90.0%** | (strict: exact gold page) |
| MRR | **0.719** | (strict: exact gold page) |
| Citation points at the gold page | **82.5%** | (strict: exact gold page) |
| Faithfulness (LLM judge, 0–1) | **0.97** | LLM judge |
| Refusal accuracy | **37.5%** | share of unanswerable questions refused |
| False refusal rate | **0.0%** | share of answerable questions refused |
| Judge replies unparsed | 0 | judge parse status |

Evidence metrics count any retrieved or cited passage that contains the question's evidence phrase; the page-based metrics — Retrieval hit@5 (strict: exact gold page), MRR (strict: exact gold page), and Citation points at the gold page (strict: exact gold page) — only credit the exact gold page. Unanswerable questions are scored only on the refusal outcome and are excluded from every metric above except the two refusal rates.

## Per question

| id | in top-k | rank | gold page cited | faithfulness | evidence in top-k | evidence rank | evidence cited | refused |
|---|---|---|---|---|---|---|---|---|
| q01 | yes | 2 | yes | 1.00 | yes | 2 | yes | no |
| q02 | yes | 1 | no | 1.00 | yes | 1 | no | no |
| q03 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q04 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q05 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q06 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q07 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q08 | yes | 1 | yes | 1.00 | yes | 3 | yes | no |
| q09 | yes | 3 | yes | 1.00 | yes | 4 | yes | no |
| q10 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q11 | yes | 1 | no | 1.00 | yes | 1 | no | no |
| q12 | yes | 2 | yes | 1.00 | yes | 2 | yes | no |
| q13 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q14 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q15 | yes | 3 | yes | 1.00 | yes | 3 | yes | no |
| q16 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q17 | yes | 2 | yes | 1.00 | yes | 2 | yes | no |
| q18 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q19 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q20 | yes | 3 | yes | 1.00 | yes | 3 | yes | no |
| q21 | yes | 2 | yes | 1.00 | yes | 2 | yes | no |
| q22 | yes | 2 | yes | 1.00 | yes | 1 | yes | no |
| q23 | yes | 2 | no | 1.00 | yes | 1 | yes | no |
| q24 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q25 | yes | 2 | yes | 1.00 | no | - | no | no |
| q26 | yes | 4 | yes | 1.00 | yes | 4 | yes | no |
| q27 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q28 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q29 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q30 | yes | 2 | yes | 1.00 | yes | 2 | yes | no |
| q31 | yes | 1 | yes | 1.00 | yes | 1 | no | no |
| q32 | no | - | no | 1.00 | no | - | no | no |
| q33 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q34 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q35 | no | - | no | 0.67 | no | - | no | no |
| q36 | yes | 2 | yes | 1.00 | yes | 2 | yes | no |
| q37 | no | - | no | 0.33 | no | - | no | no |
| q38 | no | - | no | 1.00 | no | - | no | no |
| q39 | yes | 1 | yes | 0.67 | yes | 1 | yes | no |
| q40 | yes | 1 | yes | 1.00 | yes | 1 | yes | no |
| q41 | - | - | - | - | - | - | - | yes |
| q42 | - | - | - | - | - | - | - | yes |
| q43 | - | - | - | - | - | - | - | no |
| q44 | - | - | - | - | - | - | - | no |
| q45 | - | - | - | - | - | - | - | no |
| q46 | - | - | - | - | - | - | - | no |
| q47 | - | - | - | - | - | - | - | yes |
| q48 | - | - | - | - | - | - | - | no |

Reproduce with `make eval` (needs `OLLAMA_API_KEY`, or `OPENROUTER_API_KEY` with LLM_PROVIDER=openrouter, or `ANTHROPIC_API_KEY` with LLM_PROVIDER=anthropic, plus an ingested corpus).
