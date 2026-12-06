# Lição 4: reranking e HNSW

As fases 2 e 3 cuidaram do recall: trazer o trecho certo para algum lugar entre os 30 primeiros. A Fase 4 cuida da precisão: colocar o trecho certo entre os 6 que chegam ao Claude, e reconhecer quando nenhum deles serve.

## Bi-encoder e cross-encoder

O modelo de embedding é um **bi-encoder**: ele lê a pergunta e o trecho separadamente e compara dois resumos de 1024 números. Por isso é rápido, já que o trecho foi resumido uma vez, na ingestão. Mas ele nunca vê os dois textos juntos.

O **cross-encoder** lê a pergunta e o trecho juntos, palavra contra palavra, e dá uma nota de 0 a 1 para "este trecho responde a esta pergunta". É muito mais preciso e muito mais lento: não dá para guardar nada de antemão, cada par é uma passada inteira do modelo. Por isso ele não busca, só reordena os 30 candidatos que as buscas trouxeram.

O exemplo do corpus mostra a diferença:

| Trecho | Vetor (cosseno) | Cross-encoder |
|---|---|---|
| Reserva de emergência (fala de Tesouro Selic) | 0,42 | 0,73 |
| Reranking (não fala) | 0,36 | 0,0000 |

O vetor coloca os dois perto. O cross-encoder separa por um fator de milhares.

## Os detalhes que importaram

- **A sigmoide.** O `bge-reranker-v2-m3` devolve logits, que vão de -10 a 10. Com `activation_fn=Sigmoid`, a nota vira um número de 0 a 1, e um limite como "0,02" fica legível.
- **O caminho de títulos.** O reranker lê `Reserva de emergência > Quanto guardar` antes do texto. Um título de seção sozinho ("Quanto guardar") é ambíguo; o caminho diz de que assunto ele é.
- **Uma thread separada.** O modelo roda em `asyncio.to_thread`, para que o laço de eventos continue livre. Na Fase 6, com a API, isso será a diferença entre atender outros pedidos e travar o servidor.
- **Importação tardia.** Importar o `torch` leva segundos. Só os comandos que reordenam pagam esse custo; o `rag ingest` não.
- **PyTorch só para CPU.** O `pyproject.toml` aponta o `torch` para o índice de CPU do PyTorch. As versões com CUDA somariam vários GB a um ambiente que nunca vai usar GPU.

## Não sei

Se nem o melhor candidato passa de `RAG_RERANK_MIN_SCORE`, a busca se abstém. O `rag ask` responde "I couldn't find that in your notes." sem chamar o Claude, o que economiza a chamada e evita uma resposta forçada.

O valor do limite vem de uma assimetria:
- **Recusar uma pergunta que tem resposta** perde a resposta, e o usuário não tem como saber.
- **Deixar passar uma pergunta sem resposta** custa uma chamada, e o system prompt ainda manda o Claude dizer quando não sabe. É uma segunda rede de segurança.

No corpus de exemplo, a pergunta sem resposta teve 0,0000 no melhor trecho, e a pergunta de paráfrase teve só 0,159. Com o limite em 0,1, uma paráfrase um pouco mais distante já seria recusada. O padrão ficou em 0,02.

O `rag eval --retrieval-only` agora mede isso de graça. Ele roda também as perguntas `unanswerable` e mostra:

```
abstained on 1 of 1 unanswerable (right) and 0 of 5 answerable (wrong)
```

É com essa linha, nas suas perguntas, que o limite deve ser calibrado.

## HNSW

Até aqui, toda busca por vetor comparava a pergunta com todos os chunks: exata, mas proporcional ao tamanho do índice. O HNSW é um grafo em camadas. As camadas de cima têm poucos nós e ligações longas; as de baixo, todos os nós e ligações curtas. A busca desce como quem procura um endereço: país, cidade, rua.

Ele é aproximado: pode deixar passar um vizinho verdadeiro. Dois detalhes:
- **`ef_search`** é quantos candidatos a busca mantém enquanto anda no grafo (padrão 40). Maior encontra mais e demora mais.
- **O HNSW nunca devolve mais que `ef_search` resultados.** Pedir 50 candidatos com o padrão devolveria 40, sem erro nenhum. Por isso `vector_search` sobe o `ef_search` para k quando k é maior.

`rag eval --retrieval-only --hnsw-recall` mede quantos dos 30 vizinhos exatos o índice também encontra, nas perguntas do golden set. Para comparar, ele força os dois planos: `enable_indexscan = off` para a busca exata e `enable_seqscan = off` para o índice.

Num índice pequeno, o Postgres costuma preferir a varredura exata, porque é mais barata. O índice só passa a ser usado quando compensa.

## O que os números mostraram

No corpus de exemplo, hit@6, recall e MRR ficaram em 1,000, como nas fases anteriores. O recall do HNSW também deu 1,000, porque com 7 chunks não há como errar. A abstenção acertou: recusou a única pergunta sem resposta e nenhuma das 5 com resposta.

O critério da fase (MRR@10 medido; abstenção nas `unanswerable`) só fica de pé com as suas notas.

## O que surpreendeu

- **O custo do reranker.** Com 12 threads, 30 candidatos levam cerca de 2 s com 100 palavras cada e cerca de 10 s com 500 tokens cada. O custo cresce com o tamanho do trecho, e o modelo aceita até 8192 tokens por par. O limite de 512 (`RAG_RERANKER_MAX_TOKENS`) segura o pior caso. Na VM do Proxmox, com menos núcleos, vai ser mais lento. As alavancas ficaram registradas no SPEC: menos candidatos, pares mais curtos, ONNX quantizado ou um modelo menor. Cada uma precisa ser medida contra a avaliação.
- **Um teste de recall deu 0,775 num corpus de 17 chunks.** Não era o HNSW errando: os vetores falsos dos testes empatavam em distância 1,0, e "os 10 mais próximos" virava um sorteio entre empatados. O teste passou a usar vetores aleatórios densos, que não empatam.
- **O próprio código tinha um bug na medição:** o `ef_search` era aplicado depois das consultas, não antes. A revisão pegou antes do commit.
