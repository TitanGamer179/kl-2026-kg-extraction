# KL 2026/27 — Extração de triplos RDF com LLMs, validação SHACL e filtro de incerteza

Grupo: **Daniel Ribeiro** e **Tiago Durães** (MEI — DEI, Universidade de Coimbra).
Proposta: [`docs/project_proposal.docx`](docs/project_proposal.docx) |
Relatório Final (IJCAI-27, 8 págs.): [`report/main.pdf`](report/main.pdf) ([`report/main.tex`](report/main.tex)) |
Apresentação Final (10 min): [`presentation/KL_Final_Presentation.pptx`](presentation/KL_Final_Presentation.pptx).

## Pipeline

```
CoNLL04 ──► prompt (zero / few-shot kNN do treino) ──► LLM ──► JSON ──► normalização ──► grafo RDF (RDFLib)
                                                                                      │
                          E1 zero-shot ◄─────────────────────────────────────────────┤ (sem validação)
                          E2 few-shot  ◄─────────────────────────────────────────────┤ (sem validação)
                          E3 = E2 + SHACL (pySHACL: domínio, alcance, auto-relação, conflito de tipos)
                          E4 = 5 execuções amostradas (T=0.7) → SHACL em cada → frequência do triplo ≥ τ
                          A2/A3 = E3/E4 + filtro léxico de suporte textual (entidades contíguas na frase)
```

Ablações incluídas: `E1+SHACL`, `A1` (incerteza sem SHACL), `A2/A3` (suporte textual), `--signature` (assinaturas formais explícitas no prompt), `--shots fixed` (exemplos estáticos vs. TF-IDF $k$NN) e sensibilidade ao orçamento de amostras $M \in \{1..5\}$.
$\tau$ é afinado apenas no **dev** (max F1) e aplicado ao **test**. Intervalos de confiança e testes de significância: *bootstrap* emparelhado por frase ($B=1000$).

## Resultados Principais (`Mistral-7B-Instruct-v0.3`, CoNLL04 `test`, 288 frases / 406 triplos)

| Configuração | P | R | F1 [IC 95%] | Relaxed F1 | Unsupp. | Viol. SHACL | LLM / SHACL (s) |
|---|---|---|---|---|---|---|---|
| `E1` zero-shot ($T=0$) | 0.318 | 0.222 | 0.261 [0.209, 0.313] | 0.345 | 8.5% | 26.9% (76) | 992.6 / 0.0 |
| `E1+SHACL` (abl.) | 0.430 | 0.219 | 0.290 [0.234, 0.345] | 0.382 | 5.3% | — | 992.6 / 8.4 |
| `E2` few-shot $k$NN ($k=8$) | 0.605 | 0.505 | 0.550 [0.495, 0.605] | 0.604 | 5.9% | 12.1% (41) | 955.8 / 0.0 |
| `E3` few-shot + SHACL | 0.685 | 0.502 | 0.580 [0.524, 0.632] | 0.636 | 4.7% | — | 955.8 / 10.6 |
| `A1` só incerteza ($\tau=0.6$) | 0.649 | 0.483 | 0.554 [0.496, 0.612] | 0.607 | 6.0% | — | 5238.2 / 0.0 |
| `E4` E3 + incerteza ($\tau=0.4$) | 0.659 | **0.520** | 0.581 [0.527, 0.631] | 0.645 | 6.9% | 14.0% | 5238.2 / 49.5 |
| `A2` E3 + suporte léxico | **0.718** | 0.502 | 0.591 [0.533, 0.644] | 0.649 | **0.0%** | — | 955.8 / 10.6 |
| `A3` E4 + suporte léxico | 0.708 | **0.520** | **0.599** [0.545, 0.650] | **0.664** | **0.0%** | — | 5238.2 / 57.5 |

- **Ablações de prompt (`test`):** `--signature` mantém SHACL significativo (`+2.7 pp` em E2, `P=0.701`, `F1=0.585`); `--shots fixed` cai `-18.0 pp` face a $k$NN (`F1=0.372`, `+2.8 pp` com SHACL).
- **Incerteza (`E4`):** `AUROC=0.762`, `ECE=0.135`, precisão atinge **81.1%** em $\tau=1.0$ (175 triplos unânimes) e domina `A1` em Pareto.
- **KG final (`results/ollama_mistral-7b-instruct/kg_E4_test.ttl`):** 3 741 triplos RDF, 320 `rdf:Statement` com proveniência, 303 relações únicas, **`pySHACL conforms=True`** (`none` e `rdfs`), 13 caminhos SPARQL *multi-hop* `Person→Org→Loc` + 1 cadeia `Loc→Loc→Loc`.

## Estrutura do Repositório

| Ficheiro / Pasta | Papel |
|---|---|
| `klx/data.py` | CoNLL04 → `data/processed/*.jsonl`; exemplos few-shot **só do treino** (TF-IDF $k$NN ou fixos) |
| `klx/prompts.py`, `klx/llm.py` | prompts; back-ends `ollama`, `openai` (llama.cpp/vLLM/API) e `mock` |
| `klx/extract.py` | chamadas com cache em disco (retomável), parsing JSON, normalização |
| `ontology/vocab.ttl`, `ontology/shapes.ttl` | vocabulário RDF/OWL (alinhado com `schema.org`) e formas SHACL/SHACL-SPARQL |
| `klx/kg.py` | grafo RDF, validação `pySHACL`, referência Python (teste cruzado), export global desambiguado, suite SPARQL |
| `klx/evaluate.py` | P/R/F1 estrito/relaxado, IC bootstrap, filtro de suporte, sensibilidade $M\in\{1..5\}$, ECE/AUROC, erros, 6 gráficos |
| `results/ollama_mistral-7b-instruct*/` | saídas reais `dev`/`test`, ablações `--signature` e `--shots fixed`, métricas, gráficos, KG e relatório SPARQL |
| `report/` | artigo científico final em formato oficial IJCAI-27 (`main.tex`, `references.bib`, `ijcai27.sty`, `named.bst`, `main.pdf`) |
| `presentation/` | slides finais de 10 min com notas de orador (`KL_Final_Presentation.pptx`, gerados por `scripts/build_presentation.py`) |

## Reproduzir

```powershell
python -m pip install -r requirements.txt
python scripts/fetch_data.py
python -m klx prepare
python -m unittest discover -s tests -v                   # 10 testes (pySHACL == referência, KG global, SPARQL, suporte)

# Extração principal (Ollama local + Mistral-7B-Instruct; RTX 5070 8 GB)
ollama pull mistral:7b-instruct
python -m klx extract  --split dev  --backend ollama --model mistral:7b-instruct --workers 1
python -m klx extract  --split test --backend ollama --model mistral:7b-instruct --workers 1
python -m klx evaluate --split dev  --backend ollama --model mistral:7b-instruct
python -m klx evaluate --split test --backend ollama --model mistral:7b-instruct

# Ablações de prompt
python -m klx extract --split test --backend ollama --model mistral:7b-instruct --signature --passes greedy --tag ollama_mistral-7b-instruct_sig --workers 1
python -m klx extract --split test --backend ollama --model mistral:7b-instruct --shots fixed --passes few-greedy --tag ollama_mistral-7b-instruct_fixed --workers 1
python -m klx ablate  --split test --base-tag ollama_mistral-7b-instruct --ablation-tag ollama_mistral-7b-instruct_sig --label sig
python -m klx ablate  --split test --base-tag ollama_mistral-7b-instruct --ablation-tag ollama_mistral-7b-instruct_fixed --label fixed

# Gerar apresentação a partir dos resultados reais
python scripts/build_presentation.py
```

> **`python -m klx smoke`** corre tudo com o modelo *mock* apenas para testar código. `results/mock_smoke/` não são resultados experimentais e estão excluídos do relatório e do Git.
