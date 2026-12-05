---
tags: [ia, busca]
created: 2026-11-20
---
# Busca híbrida

Combina busca por palavras com busca por vetores. Ver também [[embeddings]] e [[reranking|reranker]].

## BM25

O BM25 pontua um trecho pelas palavras da pergunta que aparecem nele, dando mais peso a termos raros e descontando trechos longos. Acha siglas e nomes exatos que o embedding confunde.

## Fusão RRF

RRF (Reciprocal Rank Fusion) junta duas listas ranqueadas somando 1/(60 + posição) de cada documento. Não precisa calibrar as notas do BM25 e do vetor, só as posições. #fusao
