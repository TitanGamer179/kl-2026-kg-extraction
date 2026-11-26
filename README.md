# KL 2026/27 — Extração de triplos RDF com LLMs, validação SHACL e filtro de incerteza

Grupo: Daniel Ribeiro e Tiago Durães. Proposta: [`docs/project_proposal.docx`](docs/project_proposal.docx).

## Pipeline

```
CoNLL04 ──► prompt (zero / few-shot kNN do treino) ──► LLM ──► JSON ──► normalização ──► grafo RDF (RDFLib)
                                                                                      │
                          E1 zero-shot ◄─────────────────────────────────────────────┤ (sem validação)
                          E2 few-shot  ◄─────────────────────────────────────────────┤ (sem validação)
                          E3 = E2 + SHACL (pySHACL: domínio, alcance, auto-relação, conflito de tipos)
                          E4 = 5 execuções amostradas (T=0.7) → SHACL em cada → frequência do triplo ≥ τ
```

Ablações baratas (sem chamadas extra ao LLM): `E1+SHACL`, `A1` (filtro de incerteza sem SHACL).
τ é escolhido no **dev** (max F1) e aplicado ao **test**. Intervalos de confiança: bootstrap por frase (1000×).

| Ficheiro | Papel |
|---|---|
| `klx/data.py` | CoNLL04 → `data/processed/*.jsonl`; exemplos few-shot **só do treino** (TF-IDF kNN) |
| `klx/prompts.py`, `klx/llm.py` | prompts; back-ends `ollama`, `openai` (llama.cpp/vLLM/API) e `mock` |
| `klx/extract.py` | chamadas com cache em disco (retomável), parsing JSON, normalização |
| `ontology/vocab.ttl`, `ontology/shapes.ttl` | vocabulário RDF (alinhado com schema.org) e formas SHACL |
| `klx/kg.py` | grafo RDF, validação pySHACL, referência Python (teste cruzado), export do KG final |
| `klx/evaluate.py` | P/R/F1, relaxado, IC bootstrap, ECE/AUROC, taxas de inválidos/violações/não suportados, erros |

## Correr

```powershell
python -m pip install -r requirements.txt
python scripts/fetch_data.py                            # descarrega CoNLL04 para data/raw
python -m klx prepare                                   # gera data/processed
python -m unittest discover -s tests -v                 # 8 testes (inclui pySHACL == referência)

# LLM local (Ollama + GGUF; cabe numa RTX 5070 8 GB)
ollama pull mistral:7b-instruct
python -m klx extract --split dev  --backend ollama --model mistral:7b-instruct
python -m klx extract --split test --backend ollama --model mistral:7b-instruct
python -m klx evaluate --split test --backend ollama --model mistral:7b-instruct
```

`extract --limit 20` para um teste rápido. Resultados em `results/<modelo>/` (`metrics_*.json`,
`table_main_*.csv/.tex`, `curve_*.csv`, `errors_*.csv`, `figures/*.png`, `kg_E4_test.ttl`).

> **`python -m klx smoke`** corre tudo com um modelo *mock* (oráculo ruidoso) só para validar o código.
> `results/mock_smoke/` **não são resultados experimentais** e não podem entrar no relatório.

## Decisões de desenho (para o relatório)

- **Avaliação estrita**: triplo = (sujeito normalizado, relação, objeto normalizado); normalização
  = minúsculas, só alfanuméricos, sem "the" inicial. Métrica *relaxada* (fronteiras) como secundária.
- **Não suportado**: sujeito ou objeto não ocorre (sequência contígua) na frase.
- **Incerteza**: frequência do triplo em 5 amostras. Não é probabilidade; ECE reportado com essa ressalva, mais AUROC.
- **Conflito de tipos / auto-relação** são restrições SHACL-SPARQL; os triplos violadores são removidos.
- O prompt por omissão descreve as relações em linguagem natural; `--signature` adiciona ainda um bloco explícito de restrições de tipos (`Person->Organization`, etc.) para ablação.
- CoNLL04 (versão SpERT) não tem frases sem relações → não mede falsos positivos em frases "vazias".
