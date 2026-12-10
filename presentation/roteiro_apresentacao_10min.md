# Roteiro Oral — Apresentação Final de KL (10:00 exatos)

**Slides:** [KL_Final_Presentation.pptx](file:///c:/Users/User/OneDrive/Desktop/Mei26_27/CL/project/presentation/KL_Final_Presentation.pptx) (10 slides)  
**Oradores:** Daniel Ribeiro (`4m55`) & Tiago Durães (`5m05`)  
**Calibração verificada:** ~1 300 palavras faladas (~135 palavras/min + ~25 s de transições = **9:45–10:00**).

---

## Mapa de Tempos e Transições

| Slide | Tempo | Duração | Orador | Meta no cronómetro |
|---|---|---|---|---|
| 1. Capa | `0:00 – 0:30` | `0:30` | **Daniel** | Acabar aos `0:30` |
| 2. Problema, RQ e KL | `0:30 – 1:30` | `1:00` | **Daniel** | Acabar a `1:30` |
| 3. Arquitetura, RDF e SHACL | `1:30 – 2:55` | `1:25` | **Daniel** | Passar ao Tiago aos `2:55` |
| 4. Resultados Principais | `2:55 – 4:20` | `1:25` | **Tiago** | Acabar aos `4:20` |
| 5. Por Relação e Ablações Prompt | `4:20 – 5:35` | `1:15` | **Tiago** | Acabar aos `5:35` |
| 6. Incerteza: P–R e Calibração | `5:35 – 6:50` | `1:15` | **Tiago** | Passar ao Daniel aos `6:50` |
| 7. Sensibilidade a $M$ e Custo | `6:50 – 7:35` | `0:45` | **Daniel** | Acabar aos `7:35` |
| 8. Análise de Erros | `7:35 – 8:30` | `0:55` | **Daniel** | Passar ao Tiago aos `8:30` |
| 9. Grafo RDF e SPARQL | `8:30 – 9:20` | `0:50` | **Tiago** | Acabar aos `9:20` |
| 10. Conclusões, Limitações e Futuro | `9:20 – 10:00` | `0:40` | **Daniel + Tiago** | Fechar aos `10:00` |

---

## Slide 1 — Capa (`0:00 – 0:30` | Daniel — 30 s)

> Bom dia. Sou o Daniel Ribeiro e, com o Tiago Durães, apresento o nosso projeto de Conhecimento e Linguagem sobre **extração automática de conhecimento em RDF com LLMs, validação SHACL e filtragem por incerteza**.
>
> A nossa tese central é simples: obter JSON estruturado de um LLM não é conhecimento verificado. Vamos mostrar, em `Mistral-7B-Instruct` sobre o CoNLL04, o ganho real de acoplar validação simbólica e incerteza.

*[Mudar para Slide 2]*

---

## Slide 2 — Problema, RQ e Ligação a KL (`0:30 – 1:30` | Daniel — 1 min)

> Os LLMs extraem relações facilmente, mas falham em duas frentes: **alucinação de esquema** — inventando 28,1% de predicados fora do vocabulário e violando tipos em 26,9% em *zero-shot* — e **alucinação paramétrica**, projetando factos ausentes da frase, como ligar *Kennedy* aos Estados Unidos sem o texto o dizer.
>
> A nossa questão de investigação é: **em que medida SHACL e estimativa de incerteza aumentam a fiabilidade dos triplos RDF, e qual o impacto na cobertura e no custo?**
>
> Estudos recentes como Zhao (2024), *LLMs4OL*, *LM-KBC*, Agrawal e *Graph-Constrained Reasoning* raramente isolam SHACL, incerteza e suporte textual no mesmo protocolo. *[Apontar cartões à direita]* Usámos o CoNLL04 completo — 1 441 frases e 1 994 triplos *gold* com **zero violações SHACL** — em **4 497 chamadas locais** na RTX 5070, com zero *data leakage* e *bootstrap* emparelhado ($B=1000$).

*[Mudar para Slide 3]*

---

## Slide 3 — Arquitetura, Ontologia RDF e SHACL (`1:30 – 2:55` | Daniel — 1 m 25 s)

> *[Apontar blocos no topo]* O *pipeline* parte do CoNLL04, constrói *prompts* *zero-shot* ou *few-shot* $k$NN por TF-IDF, corre `Mistral-7B`, faz *parsing* JSON e normalização, valida com `pySHACL` e aplica filtros de incerteza e suporte léxico antes de exportar o KG RDF.
>
> O vocabulário RDF/OWL define quatro classes mutuamente disjuntas — `Person`, `Organization`, `Location`, `Other` — e cinco relações alinhadas com `schema.org`.
>
> **Porquê SHACL em vez de RDFS/OWL?** RDFS segue a *Open-World Assumption*: perante `(IBM, Kill, Bob)`, infere que `IBM` é `Person` em vez de rejeitar. O SHACL, com `inference="none"`, valida em **mundo fechado** através de quatro regras: domínio, alcance, ausência de auto-relações e conflitos de tipo via SHACL-SPARQL.
>
> Validámos o motor com verificação cruzada `pySHACL` contra uma implementação Python independente em 60 grafos aleatórios — 100% de acordo — e desambiguámos os URIs globais por classe (`entity/<Type>/<slug>`) evitando colisões de homónimos.
>
> *[Apontar tabela]* Comparamos `E1` *zero-shot*, `E2` *few-shot* $k$NN, `E3` com SHACL e `E4` com cinco amostras, mais ablações `A1`–`A3` e *prompts*. Passo ao Tiago para os resultados.

*[Mudar para Slide 4 — Handoff Daniel → Tiago aos 2:55]*

---

## Slide 4 — Resultados Principais (`2:55 – 4:20` | Tiago — 1 m 25 s)

> Obrigado, Daniel. No conjunto de teste — 288 frases e 406 triplos *gold* — destacam-se **quatro achados significativos**.
>
> Primeiro, *[1.º cartão]* passar de *zero-shot* (`E1`) para *few-shot* $k$NN (`E2`) dá o maior salto: **+29,1 pontos percentuais** em F1 (0,261 para 0,550), reduzindo JSON inválido a zero por cento.
>
> Segundo, *[2.º cartão]* o SHACL em `E3` sobe a precisão em **+8,0 pontos** (0,605 para 0,685) e o F1 em **+2,9 pontos significativos**. Removeu **40 falsos positivos perdendo apenas 1 verdadeiro positivo**, por apenas **11,6 segundos de CPU** — 1,2% do tempo do LLM. Em *zero-shot*, o SHACL ganha +11,2 pontos de precisão perdendo também só 1 verdadeiro positivo.
>
> Terceiro, *[3.º cartão]* em F1 máximo ($\tau=0,4$ afinado no *dev*), `E4` (0,581) empata com `E3` (0,580) custando 5,5 vezes mais tempo. Mas `E4` supera `A1` — incerteza sem SHACL — em **+2,8 pontos significativos**, provando que amostragem não substitui SHACL.
>
> Quarto, *[4.º cartão]* o filtro léxico de suporte textual (`A2`/`A3`) elimina 100% das entidades não suportadas com **perda zero de Recall**, levando `A3` a **0,599 de F1 estrito** e **0,662 relaxado**.

*[Mudar para Slide 5]*

---

## Slide 5 — Por Relação e Ablações de Prompt (`4:20 – 5:35` | Tiago — 1 m 15 s)

> *[Apontar gráfico à esquerda]* Por relação, em `E3`, `Kill` atinge 0,819 de F1 com 94,4% de precisão, e `Live_In` chega a 0,674. O maior salto com SHACL ocorre em `Work_For` (**+18,9 pontos de precisão**, 0,494 para 0,683), porque o modelo confunde países (`Location`) com organizações empregadoras.
>
> *[Apontar tabela à direita]* Executámos duas ablações reais de *prompt* para responder a duas questões críticas.
>
> Primeiro: *colocar assinaturas explícitas `Person->Organization` no prompt (`--signature`) dispensa o SHACL?* **Não.** Reduz predicados inventados, mas o ganho de F1 não é significativo e o LLM continua a violar **22,9% em zero-shot e 11,6% em few-shot**. O `pySHACL` mantém ganhos significativos, chegando a 0,701 de precisão e 0,585 de F1.
>
> Segundo: *quanto vale a recuperação $k$NN?* Substituir TF-IDF $k$NN por oito exemplos fixos faz o F1 cair **18,0 pontos** (0,550 para 0,372), provando que a seleção dinâmica domina o ganho *few-shot*. Mesmo aí, o SHACL soma +2,8 pontos sem perder *Recall*.

*[Mudar para Slide 6]*

---

## Slide 6 — Incerteza: Precisão–Cobertura e Calibração (`5:35 – 6:50` | Tiago — 1 m 15 s)

> O valor real de `E4` não está no F1 máximo, mas no **controlo de risco**, visível à esquerda.
>
> *[Apontar gráfico à esquerda]* Variando $\tau$ de 0,2 a 1,0, `E4` vai de alta cobertura (58,6% de *Recall*) até alta precisão: exigindo unanimidade 5 em 5 ($\tau=1,0$), a precisão sobe para **81,1%** em 175 triplos — mais 12,6 pontos acima de `E3`. Crucialmente, `E4` **domina `A1` em Pareto** em todos os limiares, confirmando complementaridade entre SHACL e incerteza.
>
> *[Apontar gráfico à direita]* No diagrama de fiabilidade, apesar do bom poder discriminativo (**AUROC = 0,762**), a curva cai abaixo da diagonal, com **ECE = 0,135**. Nos 175 triplos unânimes, 18,9% são erros consistentes repetidos em todas as amostras.
>
> Isto confirma a nossa premissa e Bickford Smith (2025): **frequência sob amostragem mede estabilidade, não probabilidade calibrada de verdade**, embora seja muito útil para ordenação e abstenção. Passo ao Daniel.

*[Mudar para Slide 7 — Handoff Tiago → Daniel aos 6:50]*

---

## Slide 7 — Sensibilidade a $M = 1..5$ e Custo (`6:50 – 7:35` | Daniel — 45 s)

> Como cinco amostras elevam o tempo de 16 minutos em `E3` para 87 minutos em `E4`, testámos o orçamento de amostras $M$ de 1 a 5.
>
> *[Apontar painel esquerdo]* O F1 satura logo em **$M=2$ ou $M=3$** (0,585 e 0,584), por 40 a 60% do custo.
>
> *[Apontar painel direito]* Já o ranking e a calibração melhoram até $M=5$ — AUROC de 0,500 para 0,762 e ECE de 0,343 para 0,135 — com o maior ganho até $M=3$.
>
> Regra prática: com orçamento limitado, **`A2` (`E3+suporte`, 1× LLM)** domina; para precisão acima de 78–80%, usar `E4` com $M=3$–$5$ e $\tau \ge 0,8$.

*[Mudar para Slide 8]*

---

## Slide 8 — Análise de Erros (`7:35 – 8:30` | Daniel — 55 s)

> *[Apontar barras à esquerda]* Decompondo os falsos positivos: de `E2` para `E3`, o SHACL reduz `wrong_relation` de 9 para 1 e relações espúrias de 82 para 57; o suporte léxico em `A2` elimina os 14 não suportados restantes, sobrando 57 espúrias bem tipadas e 20 fronteiras.
>
> Três casos reais do teste ilustram cada mecanismo:
> - Em `test-0007`, `(Anastas Mikoyan, Work_For, Soviet:Location)` foi rejeitado pelo SHACL por erro de alcance.
> - Em `test-0006`, `(Kennedy, Live_In, U.S.)` não existia na frase; passou no SHACL, mas foi eliminado por `A2`/`A3`.
> - Em `test-0000` e `test-0016`, fronteiras como *"Arab east Jerusalem"* vs. *"Jerusalem"* explicam o salto de **+5,6 a +6,3 pontos** no F1 relaxado.
>
> Passo ao Tiago para o grafo RDF final.

*[Mudar para Slide 9 — Handoff Daniel → Tiago aos 8:30]*

---

## Slide 9 — Grafo RDF Exportado e SPARQL (`8:30 – 9:20` | Tiago — 50 s)

> O grafo final exportado em Turtle para `E4` contém **3 741 triplos RDF**, sete alinhamentos `schema.org`, **320 declarações reificadas** com proveniência e confiança, e **303 relações únicas** deduplicadas — com **`pySHACL conforms=True`** em `inference="none"` e `"rdfs"`.
>
> *[Apontar consulta SPARQL]* A nossa suite SPARQL descobre **13 caminhos *multi-hop*** `Person→Org→Loc` — como *Kenneth Starr → U.S. Circuit Court of Appeals → District of Columbia* ou *Ernesto Zedillo → PRI → Mexico* — mais a cadeia transitiva *stock exchange district → Valparaiso → Chile*.
>
> Criticamente, o *join* expôs também que `Jeff Widener → AP` se cruza com sete cidades de *dateline* da `AP`, mostrando que fundir notícias sem qualificação temporal/local gera inferências demasiado amplas.

*[Mudar para Slide 10 — Handoff conjunto aos 9:20]*

---

## Slide 10 — Conclusões, Limitações e Futuro (`9:20 – 10:00` | Daniel 20 s + Tiago 20 s)

> **[Daniel — 20 s]:**
> Respondendo à nossa questão: o SHACL é altamente rentável (+8,0 pontos de precisão por 11,6 s) e insubstituível por *prompts* ou amostragem; a incerteza desbloqueia 81,1% de precisão em $\tau=1,0$ apesar da sobreconfiança; e o suporte léxico elimina alucinações extrínsecas levando o F1 a 0,599.
>
> **[Tiago — 20 s]:**
> Como limitações, avaliámos apenas um modelo 7B no CoNLL04 (sem frases vazias) e sem correferência de *aliases*. Em trabalho futuro, propomos Qwen2.5/Llama-3.1 em DocRED/TACRED, comparação com descodificação restringida, calibração pós-hoc e ligação a Wikidata.
>
> Muito obrigado — ficamos disponíveis para perguntas.

---

## Plano B de Ritmo (na sala)
- **Atrasados aos `5:35` (fim do Slide 5)?** Resumir Slide 7 numa frase (*"F1 satura em M=2–3, AUROC/ECE melhoram até M=5; A2 para baixo custo, E4 para alta precisão"*) → ganha `20 s`.
- **Adiantados aos `8:30`?** Ler um exemplo concreto do bloco Turtle no Slide 9 (`ex:stmt/104`, `confidence 1.0`, `sourceSentence "test-0093"`).
- **Perguntas difíceis:** rever [guia_defesa_cl.md](file:///C:/Users/User/.gemini/antigravity/brain/0dc813db-31fc-4d3e-aa11-db1afa4ae158/guia_defesa_cl.md) (top 3: OWA vs CWA, porque `AUROC(A1) > AUROC(E4)`, e porque `--signature` não substitui SHACL).
