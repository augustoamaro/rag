# Lição 2: chunking pela estrutura da nota

A Fase 1 cortava as notas em janelas de 500 tokens, sem olhar o que havia nelas. Agora cada seção vira um chunk. O chunking é a alavanca mais barata do RAG: não custa nenhuma chamada de modelo e muda tudo o que vem depois.

## O problema do corte cego

Uma janela de tamanho fixo junta o fim de uma seção com o começo da outra. O vetor desse chunk vira uma média de dois assuntos e não fica perto de nenhuma das duas perguntas. O nome do chunk também sai errado: ele leva o título de onde começa, mesmo quando a maior parte fala de outra coisa.

Quem escreveu a nota já disse onde cada assunto começa e termina: são os títulos.

## As três regras

`chunk_by_headings` segue três regras:

1. **Cada seção vira um chunk.** Títulos `#`, `##` e `###` abrem uma seção nova. Os `####` ficam dentro da seção, porque costumam ser detalhes do mesmo assunto. O chunk carrega o caminho de títulos (`Café > Extração > Amargor`), que vira o nome da citação.
2. **Seção longa é cortada nos parágrafos.** Acima de 800 tokens, os parágrafos são empacotados em pedaços de até 800. Cada pedaço repete o último parágrafo do anterior quando ele cabe em 15% do limite. Um parágrafo maior que o limite sozinho cai no corte fixo da Fase 1.
3. **Seção curta se junta a uma vizinha.** Abaixo de 100 tokens, três linhas sozinhas dão um vetor fraco. A seção curta se junta à anterior; se não houver anterior, a seguinte se junta a ela. A junção só acontece dentro do mesmo ramo de títulos e se o resultado couber em 800 tokens. O chunk juntado fica com o caminho de títulos do primeiro.

## O bug que os testes pegaram

Na primeira versão, o corte por parágrafos tratava a linha do título como mais um parágrafo, de 3 tokens. Às vezes ela ficava sozinha num chunk. Outras vezes a regra 3 a colava no fim da seção anterior, e os pedaços da seção perdiam o próprio título.

A correção foi repetir o título no começo de cada pedaço. Cada pedaço passa a se explicar sozinho, e o título nunca fica solto. O teste que pegou isso não era de chunking: era o da configuração, que usou um limite pequeno o bastante para cortar uma seção.

## A limpeza do Obsidian

O texto que vira vetor agora é prosa:
- `[[reranking|o reranker]]` vira "o reranker", que é o que um leitor vê.
- `[[nota#Seção]]` vira "nota > Seção".
- `![[imagem.png]]` some, porque não é texto desta nota.
- Os alvos dos links e as `#tags` (do frontmatter e do meio do texto) vão para as colunas `tags` e `links` de `documents`, criadas pela migração `0002`. Ainda ninguém as usa na busca, mas filtrar por tag e seguir links passam a ser possíveis.
- Blocos de código ficam como estão: `[[x]]` dentro de um bloco de código não é link.

O hash da nota continua vindo do arquivo como foi escrito. Assim, qualquer edição, mesmo só num link, dispara a reindexação.

## Dois chunkers, uma config

O chunker de tamanho fixo não foi apagado. `RAG_CHUNKER=fixed` o traz de volta, e as duas versões podem ser medidas no mesmo código:

```bash
RAG_CHUNKER=fixed uv run rag ingest --full
uv run rag eval --retrieval-only
uv run rag ingest --full          # volta para headings, o padrão
uv run rag eval --retrieval-only
```

O `--full` é obrigatório ao trocar de chunker: a ingestão incremental só olha se a nota mudou, não se o jeito de cortar mudou.

## O que os números mostraram

No corpus de exemplo, os dois chunkers tiram 1,000 em tudo. As 7 notas de exemplo são curtas, e cada uma vira um único chunk nos dois casos, então o exemplo não distingue um do outro.

A comparação que vale sai das suas notas e do seu golden set: a mesma pergunta, os dois chunkers, uma linha em `docs/experiments.md` para cada. A expectativa é o hit@6 subir nas perguntas `lookup`, que dependem de um trecho só.

## O que surpreendeu

- **O título solto** foi achado por um teste de configuração, não pelos testes do chunker. Vale escrever testes com números pequenos o bastante para forçar os casos de borda.
- **A regra da seção curta precisou de duas direções.** Só juntar com a seguinte deixava a última seção curta de cada nota sozinha.
- **`#3`, `C#` e `pagina#secao` não são tags.** A regra do Obsidian pede um espaço antes e pelo menos uma letra.
