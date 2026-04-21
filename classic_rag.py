import asyncio
from dataclasses import dataclass, field
from typing import Optional

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


@dataclass
class RAGConfig:
    """Configuration for the Classic RAG pipeline."""
    collection_name: str = "knowledge_base"
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 4
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.0


@dataclass
class RetrievalResult:
    """Result from a retrieval operation."""
    query: str
    documents: list[Document]
    scores: list[float] = field(default_factory=list)


class ClassicRAG:
    """
    Classic RAG pipeline: embed documents, retrieve relevant chunks,
    and generate answers augmented with retrieved context.
    """

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.embeddings = OpenAIEmbeddings(model=self.config.embedding_model)
        self.llm = ChatOpenAI(
            model=self.config.llm_model,
            temperature=self.config.temperature,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        self.vectorstore: Optional[Chroma] = None

    def ingest_documents(self, documents: list[Document]) -> int:
        """
        Split documents into chunks and store them in the vector database.

        Args:
            documents: List of LangChain Document objects to ingest.

        Returns:
            Number of chunks stored.
        """
        chunks = self.text_splitter.split_documents(documents)

        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name=self.config.collection_name,
        )

        print(f"Ingested {len(documents)} documents → {len(chunks)} chunks")
        return len(chunks)

    def retrieve(self, query: str) -> RetrievalResult:
        """
        Retrieve the most relevant chunks for a given query.

        Args:
            query: The user's question or search query.

        Returns:
            RetrievalResult with matched documents and similarity scores.
        """
        if not self.vectorstore:
            raise ValueError("No documents ingested. Call ingest_documents() first.")

        results = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=self.config.top_k
        )

        documents = [doc for doc, _ in results]
        scores = [score for _, score in results]

        return RetrievalResult(query=query, documents=documents, scores=scores)

    async def generate(self, query: str) -> str:
        """
        Full RAG pipeline: retrieve context and generate an answer.

        Args:
            query: The user's question.

        Returns:
            The LLM-generated answer grounded in retrieved context.
        """
        retrieval = self.retrieve(query)

        context = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in retrieval.documents
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a helpful assistant. Answer the user's question based "
                "ONLY on the provided context. If the context doesn't contain "
                "enough information, say so clearly.\n\n"
                "Context:\n{context}"
            )),
            ("human", "{question}"),
        ])

        chain = prompt | self.llm
        response = await chain.ainvoke({
            "context": context,
            "question": query,
        })

        return response.content


# --- Example usage ---

SAMPLE_DOCUMENTS = [
    Document(
        page_content=(
            "Retrieval-Augmented Generation (RAG) is a technique that combines "
            "information retrieval with text generation. It was introduced by "
            "Lewis et al. in 2020. RAG first retrieves relevant documents from "
            "a knowledge base, then uses them as context for the language model "
            "to generate more accurate and grounded responses."
        ),
        metadata={"source": "rag_overview.md"},
    ),
    Document(
        page_content=(
            "Vector databases store data as high-dimensional vectors (embeddings). "
            "Popular options include ChromaDB, Pinecone, Weaviate, and Qdrant. "
            "They enable similarity search by finding vectors closest to a query "
            "vector using metrics like cosine similarity or dot product."
        ),
        metadata={"source": "vector_databases.md"},
    ),
    Document(
        page_content=(
            "Text embedding models convert text into dense vector representations. "
            "OpenAI's text-embedding-3-small produces 1536-dimensional vectors. "
            "These embeddings capture semantic meaning, allowing similar concepts "
            "to have vectors that are close together in the embedding space."
        ),
        metadata={"source": "embeddings_guide.md"},
    ),
    Document(
        page_content=(
            "Chunking strategies significantly affect RAG quality. Common approaches "
            "include fixed-size chunking, recursive character splitting, semantic "
            "chunking, and sentence-window chunking. The optimal chunk size depends "
            "on the use case — smaller chunks improve precision but may lose context, "
            "while larger chunks preserve context but may dilute relevance."
        ),
        metadata={"source": "chunking_strategies.md"},
    ),
]


async def main():
    rag = ClassicRAG()
    rag.ingest_documents(SAMPLE_DOCUMENTS)

    questions = [
        "What is RAG and who introduced it?",
        "What are the popular vector databases?",
        "How does text embedding work?",
    ]

    for question in questions:
        print(f"\nQ: {question}")
        answer = await rag.generate(question)
        print(f"A: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
