# Lição 0: fundação

Nenhum RAG ainda. Esta fase monta o chão onde tudo vai rodar e cria a régua que vai medir cada fase seguinte.

## Avaliar antes de construir

O golden set é a régua do projeto. Sem ele, cada técnica nova "parece melhor" e não há como saber se ajudou. Por isso ele vem antes de qualquer código de busca.

O schema em `src/rag/evaluation/golden.py` impede perguntas mal escritas:

- Uma pergunta respondível precisa dizer onde está a resposta (`caminho.md#titulo`). Sem isso não dá para calcular hit@k.
- Uma pergunta `unanswerable` não pode citar fonte. Ela mede se o sistema sabe dizer "não sei".
- Ids repetidos são recusados. Senão, uma pergunta contaria duas vezes na média.

**Sua tarefa desta fase:** escrever cerca de 40 perguntas sobre suas notas em `evals/private/golden.jsonl`, que fica fora do git. A distribuição está no `SPEC.md` §6. Escreva as `paraphrase` com palavras diferentes das da nota; se copiar as palavras, a busca por palavras vai parecer melhor do que é.

## Configuração tipada

`Settings` (pydantic-settings) lê o `RAG_DATABASE_URL` uma vez. Se faltar, ou se não for um endereço de Postgres, o programa para na hora de subir, com a mensagem certa, em vez de quebrar no meio de uma pergunta. É o princípio de falhar alto na fronteira: valida na entrada, e dali para dentro confia no tipo.

## Por que Postgres com pgvector

Um banco só guarda as notas, os trechos e os vetores. A busca por vetor vira SQL:

```python
select(Chunk).order_by(Chunk.embedding.cosine_distance(query)).limit(6)
```

A distância de cosseno mede o ângulo entre dois vetores: 0 quando apontam para o mesmo lado (mesmo sentido), 1 quando são perpendiculares (nada a ver). O teste `test_nearest_chunk_comes_first_by_cosine_distance` prova isso com dois vetores de 1024 dimensões.

Ainda não há índice de vetor. Com poucos milhares de trechos, o Postgres compara a pergunta com todos (busca exata) em milissegundos. O índice HNSW entra na Fase 4, quando vamos medir quanto de precisão ele troca por velocidade.

## Migrações

O schema só muda por migração do Alembic, um arquivo versionado com `upgrade` e `downgrade`. Isso dá duas garantias: qualquer máquina chega no mesmo banco com `alembic upgrade head`, e toda mudança passa por revisão.

O autogenerate compara os modelos com o banco e escreve um rascunho, mas não enxerga tudo. Nesta fase ele esqueceu o `CREATE EXTENSION vector` e o `import` do pgvector. Por isso toda migração é revisada à mão, e o CI roda `alembic check` para falhar se modelo e migração divergirem.

## Testes que usam o banco de verdade

Os testes de integração constroem o schema com as migrações reais, num banco separado (`rag_test`). Cada teste roda dentro de uma transação desfeita no fim, então um não suja o outro. Mock de banco testaria o mock; aqui testamos o que vai para produção.

## O que surpreendeu

- O Fedora usa SELinux, que bloqueou o Postgres de ler o script montado do disco. O sufixo `:z` no volume do Compose reetiqueta o diretório.
- Depois de um erro de unicidade, o SQLAlchemy já desfaz a transação. O fixture precisa checar `transaction.is_active` antes de desfazer de novo.
