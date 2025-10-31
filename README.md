graph LR
A[Documents] --> B[Hybrid Retrieval]
B --> C[Vector Search / FAISS]
B --> D[BM25 Keyword Search]
C & D --> E[Re-ranking]
E --> F[LLM Generation / GPT-4]
F --> G[Cited Answers]
H[User Query] --> B




Highlights

🔹 Multi-stage retrieval (Hybrid + Re-ranking)

🔹 Query rewriting (HyDE technique)

🔹 Citation-based generation

🔹 Modular and scalable architecture

🔹 Evaluation-driven development



Tech Stack

Python · LangChain · FAISS

OpenAI / HuggingFace / Cohere APIs

FastAPI / Docker for deployment

RAGAS for evaluation



This Retrieval-Augmented Generation (RAG) system is a **hybrid AI framework** that combines semantic search, keyword retrieval, and large language models (LLMs) to deliver accurate, source-cited responses. It leverages **FAISS** for local vector storage, **BM25** for keyword-based search, and **GPT models** for contextual generation, ensuring high performance and factual consistency.

The **embedding layer** uses models like `BAAI/bge-base-en-v1.5` or `bge-large-en-v1.5`, optimized for cosine similarity and retrieval accuracy. These embeddings transform text into high-dimensional vectors that capture semantic meaning, powering the system’s vector search. It also supports alternative embeddings such as OpenAI’s `text-embedding-3` series or Cohere models for flexibility in different deployment environments.

For **vector storage and retrieval**, FAISS serves as the default backend, providing a local, efficient, and scalable similarity search mechanism. The system can also connect to cloud-based databases such as Pinecone, Weaviate, or Chroma for larger-scale or distributed setups, making it adaptable to both development and production workflows.

The **generation pipeline** is powered by LLMs like GPT-4 or GPT-3.5-turbo, configured for balanced creativity and precision with a temperature of 0.3. The pipeline supports techniques like **query rewriting (HyDE)**, **cross-encoder re-ranking**, and **citation-aware prompting**, which improve relevance, reasoning, and transparency in generated answers. Open-source alternatives such as Llama 3, Mistral, or Zephyr can also be integrated.

Finally, the system includes a **RAGAS-based evaluation framework** that measures answer faithfulness, context recall, and relevance to ensure reliable performance. Together, these components create a modular, cost-efficient, and scalable RAG architecture designed for real-world applications in knowledge retrieval, chatbots, and information systems.
