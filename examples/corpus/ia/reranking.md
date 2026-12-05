# Reranking

## Cross-encoder

O reranker lê a pergunta e o trecho juntos e dá uma nota de relevância. É lento demais para o corpus inteiro, então reordena só os 30 primeiros candidatos da [[busca-hibrida]].
