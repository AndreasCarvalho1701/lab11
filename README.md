# Laboratório 09 - RAG com HNSW, HyDE e Cross-Encoder

Este repositório implementa um pipeline simples de RAG voltado para busca em fragmentos de manuais médicos. A consulta do usuário é escrita em linguagem comum, passa por uma transformação HyDE, entra em um índice vetorial HNSW e depois é reordenada por um cross-encoder.

O exemplo padrão usa a consulta:

```text
dor de cabeça latejante e luz incomodando
```

## Como executar

Instale as dependências:

```bash
pip install -r requirements.txt
```

Execute a demonstração reprodutível:

```bash
python rag_hnsw_hyde.py
```

Para usar um LLM real na etapa HyDE, configure a chave da OpenAI e altere o provedor:

```bash
set OPENAI_API_KEY=sua_chave
python rag_hnsw_hyde.py --hyde-provider openai
```

Também é possível testar outra pergunta:

```bash
python rag_hnsw_hyde.py --query "ardendo para urinar e indo ao banheiro toda hora"
```

## Estrutura do pipeline

1. A base simulada contém 24 fragmentos médicos com linguagem técnica.
2. Os textos são convertidos em embeddings densos com `sentence-transformers/all-MiniLM-L6-v2`.
3. Os vetores são normalizados e inseridos em `faiss.IndexHNSWFlat`, usando produto interno sobre vetores normalizados para representar similaridade de cosseno.
4. A função HyDE transforma a pergunta coloquial em um documento hipotético mais próximo do vocabulário técnico.
5. O HNSW recupera os 10 documentos mais próximos.
6. O `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` reavalia a query original contra cada candidato e retorna os 3 melhores documentos finais. Foi escolhido um modelo multilíngue porque a base e as perguntas estão em português.

## HNSW, M, ef_construction e memória

O KNN exato compara a consulta contra todos os vetores da base. Ele é simples e preciso, mas o custo de busca cresce diretamente com a quantidade de documentos, porque nada evita a varredura completa.

O HNSW organiza os vetores em um grafo navegável com camadas. O parâmetro `M` controla quantas conexões cada nó tende a manter. Quando `M` aumenta, o grafo fica mais conectado e a busca costuma encontrar bons vizinhos com menos risco de se perder, mas cada vetor passa a guardar mais links. Isso aumenta o consumo de RAM.

O `ef_construction` controla o esforço usado durante a construção do índice. Valores maiores fazem o algoritmo avaliar mais candidatos antes de fixar as conexões do grafo. Em geral, isso melhora a qualidade do índice, mas deixa a indexação mais lenta e também pode aumentar o uso temporário de memória durante a montagem.

Em comparação com KNN exato, o HNSW troca parte da simplicidade por uma estrutura auxiliar em memória. O ganho está no tempo de consulta: em bases maiores, ele evita comparar a query com todos os vetores. O custo é que, além dos embeddings, o servidor precisa manter as listas de vizinhos do grafo. Por isso `M` e `ef_construction` devem ser escolhidos com cuidado quando a RAM é limitada.

## Nota sobre uso de IA

Partes deste laboratório foram geradas/complementadas com IA, revisadas e validadas por André.
