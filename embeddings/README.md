## Multilingual embeddingss
Multilingual embeddings obtained from:
- qwen/qwen3-embedding-8b model
    - on cluster via OpenRouter
- paraphrase-multilingual-MiniLM-L12-v2 (as recommended in https://maartengr.github.io/BERTopic/faq.html#which-embedding-model-should-i-choose)
    - 
  
In the experiments they appear in BERTopic pipeline on the place where 
otherwise English translations where embedded to perform HDBSCAN for initial grouping.