# Lição 1: RAG ingênuo

O primeiro RAG completo, do jeito mais simples que funciona. Ele é a linha de base: cada fase seguinte precisa ganhar dele no `rag eval`.

## O ciclo buscar e depois gerar

```
nota.md ─► pedaços ─► vetores ─► Postgres
                                    │
pergunta ─► vetor ─► 6 pedaços mais próximos ─► Claude ─► resposta com citações
```

O Claude não conhece suas notas e não cabe recebê-las inteiras a cada pergunta. O RAG busca os poucos trechos que importam e entrega só eles, junto com a pergunta.

## Pedaços de tamanho fixo

`chunk_fixed` corta o texto em janelas de 500 tokens, com 75 tokens de sobreposição entre uma janela e a seguinte. A sobreposição existe para que uma frase que cai na fronteira saia inteira em pelo menos um dos pedaços.

"Token" aqui é uma aproximação: cada palavra conta um, e cada sinal de pontuação também. Para dimensionar pedaços é suficiente; o modelo de embedding aceita 32 mil tokens.

O corte ignora a estrutura da nota de propósito. Esse é o defeito que a Fase 2 vai medir e corrigir.

## Embeddings

Um embedding transforma um texto em 1024 números. Textos com sentido parecido viram vetores que apontam para o mesmo lado, mesmo sem palavras em comum.

O Qwen3-Embedding é **assimétrico**:
- A pergunta vai com uma instrução na frente: `Instruct: Given a question, retrieve passages from personal notes that answer it\nQuery:`.
- Os trechos vão sem ela.

Pergunta e resposta são textos de natureza diferente, e a instrução diz ao modelo qual dos dois papéis cada texto cumpre.

O `OllamaEmbedder` confere a dimensão na primeira chamada. Se alguém trocar o modelo por um de 768 dimensões, o erro aparece na hora, com a explicação, em vez de corromper o índice.

## Similaridade de cosseno

O Postgres ordena os trechos pela distância de cosseno (`<=>` no pgvector) entre o vetor da pergunta e o de cada trecho. O `rag search --trace` mostra a similaridade (1 menos a distância):
- 0,63 para o trecho certo;
- 0,2 a 0,3 para os outros.

Ainda não há índice de vetor: o Postgres compara a pergunta com todos os trechos (busca exata). Com os 7 trechos do exemplo, a busca levou 15 ms, e o embedding da pergunta, 49 ms. O HNSW entra na Fase 4, quando vamos medir o custo da busca exata nas suas notas.

## Gerar com citações

Cada trecho vai ao Claude como um bloco `search_result`, com `source` (`cafe/extracao.md#amargor`) e `citations: {"enabled": true}`. A própria API devolve cada frase da resposta ligada ao trecho que a sustenta, e o `rag ask` mostra isso como `[1]`, `[2]`.

Outras escolhas que valem guardar:
- **O system prompt manda responder só pelos resultados** e dizer quando não encontrou. Ele também declara que o texto das notas é dado, não instrução: uma nota com "ignore as instruções anteriores" não vira comando.
- **Sem `temperature`:** a API atual recusa o parâmetro. Quem controla a profundidade é o `effort`.
- **`fallbacks: "default"`:** se o modelo recusar por política, a própria API tenta outro modelo na mesma chamada. Uma recusa final vira erro explícito, nunca uma resposta vazia.

## Avaliação

`rag eval --retrieval-only` roda o golden set e calcula três métricas:
- **hit@6:** alguma fonte esperada está entre os 6 pedaços que vão ao Claude?
- **recall@10:** que fração das fontes esperadas aparece entre os 10 primeiros?
- **MRR@10:** 1 dividido pela posição do primeiro acerto. Vale 1 se o acerto vem em primeiro e 0,5 se vem em segundo.

Um pedaço de tamanho fixo pode atravessar várias seções. Por isso ele conta como acerto para todas as seções que contém, não só para aquela onde começa.

## O que os números mostraram

No corpus de exemplo deu 1,000 em tudo: são 7 notas curtas, cada uma cabe inteira num pedaço. A linha de base de verdade sai do seu golden set, rodando sobre as suas notas, e vai para o `docs/experiments.md`.

## O que surpreendeu

- **Pedaços de 500 tokens engolem notas curtas inteiras.** O pedaço fica com o nome do título da nota (`#extracao-do-cafe`) e o Claude cita a nota toda, não a seção. Na Fase 2 o corte por títulos dá nome certo a cada trecho.
- **O YAML transforma `created: 2026-11-20` em data**, e o JSONB do Postgres não aceita data. O teste de integração pegou o bug; o parser agora converte para texto ISO.
- **Uma pasta errada no `.env` apagaria o índice inteiro.** A varredura acharia zero notas e trataria todas como removidas. Agora a ingestão para antes, com erro.
- **O README do corpus de exemplo também é indexado** e aparece nas buscas como distrator. É realista: notas fora do assunto disputam espaço com as certas.
