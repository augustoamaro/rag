# Lição 3: busca híbrida

A busca por vetor acha sentido, mas tropeça em palavras exatas. A busca por palavras faz o contrário. A Fase 3 roda as duas e junta as listas pela posição de cada trecho.

## Onde o vetor falha

Pergunte "Tesouro Selic ou CDB?" no corpus de exemplo e olhe só a busca por vetor:

```
1. 0.4210  financas/reserva.md#reserva-de-emergencia
2. 0.3687  ia/busca-hibrida.md#busca-hibrida
3. 0.3647  ia/reranking.md#reranking
```

A nota certa vem em primeiro, mas as duas seguintes não falam nada de Tesouro Selic e ficam a 0,05 dela. O embedding resume o texto num ponto de 1024 dimensões, e nomes próprios, siglas e números pesam pouco nesse resumo. Numa coleção maior, com várias notas sobre dinheiro, o trecho que cita "Tesouro Selic" pode cair para o décimo lugar.

A busca por palavras devolve só a nota que tem essas palavras. É o que o `--mode fts` mostra.

## Busca por palavras no Postgres

Três peças, todas na migração `0003`:

1. **A configuração `pt_unaccent`.** É a configuração portuguesa do Postgres, com os acentos tirados antes do radical. Cada palavra vira um radical: "Reserva" e "reservas" viram `reserv`, "emergência" e "emergencia" viram `emergenc`. Palavras vazias como "de", "o" e "que" somem.
2. **Uma coluna `tsv` gerada.** O Postgres a recalcula a cada escrita, então ela nunca fica desatualizada. As palavras ganham peso pela origem: título (A), contexto da Fase 5 (B) e texto (C).
3. **Um índice GIN.** Ele aponta de cada radical para os chunks que o contêm, como o índice remissivo de um livro.

A consulta está escrita à mão em `retrieve/lexical.py`, porque ela é a lição. O detalhe que mais importa é o **OU**:
- O `plainto_tsquery` junta as palavras da pergunta com E, e então um chunk precisaria ter todas elas. "quanto devo guardar na reserva?" exigiria "quant", "dev", "guard" e "reserv" no mesmo trecho.
- Uma pergunta não é uma busca por palavras-chave. A consulta troca `&` por `|`, e o `ts_rank_cd` coloca na frente os chunks com mais palavras da pergunta, mais próximas entre si e de preferência no título.

## RRF: juntar listas pela posição

A similaridade de cosseno vai de -1 a 1. O `ts_rank_cd` não tem teto e muda de escala a cada pergunta. Somar os dois exigiria calibrar um contra o outro.

O Reciprocal Rank Fusion ignora as notas e usa só as posições:

```
score = Σ 1 / (60 + posição em cada lista)
```

- Um trecho em primeiro nas duas listas soma 1/61 + 1/61 = 0,0328.
- Um trecho em primeiro numa lista só fica com 0,0164, menos que um trecho em segundo nas duas (2/62 = 0,0323).

Concordar vale mais que brilhar numa lista só. O 60 vem do artigo original (Cormack e outros, 2009): ele achata a diferença entre o 1º e o 10º lugar, para que nenhuma lista domine com um único acerto.

Cada lista entrega 30 candidatos (`RAG_SEARCH_CANDIDATES`), e os 6 primeiros da fusão vão para o Claude. Com 30, um trecho que só uma das buscas achou ainda tem chance.

## Concorrência sem duas sessões

A busca por palavras não precisa do embedding. O `retrieve` dispara as duas esperas ao mesmo tempo com `asyncio.gather`: o Ollama calcula o vetor da pergunta enquanto o Postgres faz a busca por palavras. A sessão do banco continua com uma consulta por vez, porque o embedding é HTTP, não SQL. No trace, a busca por palavras (8 ms) some dentro do embedding (50 ms).

## Três modos, uma config

`RAG_SEARCH_MODE` (ou `--mode`) escolhe:
- `dense`: só vetores, como na Fase 1;
- `fts`: só palavras;
- `hybrid`: as duas, fundidas. É o padrão.

Com isso, a avaliação compara os três no mesmo índice:

```bash
uv run rag eval --retrieval-only --mode dense
uv run rag eval --retrieval-only --mode fts
uv run rag eval --retrieval-only --mode hybrid
```

O `rag search --trace` mostra, em cada trecho, onde cada lista o colocou (`dense #2, fts #1`) e quanto tempo levou cada passo.

## O que os números mostraram

No corpus de exemplo, os três modos tiram 1,000 em tudo. Até a busca só por palavras acerta a pergunta de paráfrase, porque com 7 notas curtas quase qualquer palavra em comum basta.

O critério da fase é: as perguntas `keyword` sobem no `hybrid` em relação ao `dense`, sem piorar as `paraphrase`. Isso só aparece com as suas notas e o seu golden set.

## O que surpreendeu

- **Tirar o acento muda o radical.** O radicalizador português espera acentos: depois do `unaccent`, "atenção" vira `atenca` e "atenções" vira `atenco`, e os dois não se encontram mais. Mesmo assim vale: ignorar acento acerta muito mais buscas do que esse plural erra, e o vetor cobre a falha.
- **A primeira busca levou 800 ms de embedding.** É o Ollama carregando o modelo na memória; as seguintes levam 50 ms. Vale lembrar disso ao medir latência.
- **O E padrão do Postgres não serve para perguntas.** Com E, uma pergunta comum em linguagem natural não acharia quase nada.
