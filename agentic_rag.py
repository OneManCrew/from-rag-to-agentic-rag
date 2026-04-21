import asyncio
from dataclasses import dataclass, field
from typing import Optional, Any

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate


@dataclass
class AgenticRAGConfig:
    """Configuration for the Agentic RAG system."""
    collection_name: str = "agentic_kb"
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 4
    embedding_model: str = "text-embedding-3-small"
    agent_model: str = "gpt-4o"
    temperature: float = 0.0


class SemanticSearchTool:
    """
    Wraps the vector store as a tool that an agent can invoke.
    The agent decides when and how to use it.
    """

    def __init__(self, config: AgenticRAGConfig):
        self.config = config
        self.embeddings = OpenAIEmbeddings(model=config.embedding_model)
        self.vectorstore: Optional[Chroma] = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

    def ingest(self, documents: list[Document]) -> int:
        """Ingest documents into the vector store."""
        chunks = self.text_splitter.split_documents(documents)
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name=self.config.collection_name,
        )
        print(f"Ingested {len(documents)} docs → {len(chunks)} chunks")
        return len(chunks)

    def search(self, query: str, top_k: Optional[int] = None) -> str:
        """
        Search the vector store and return formatted results.

        Args:
            query: The search query (can be reformulated by the agent).
            top_k: Number of results to return.

        Returns:
            Formatted string with retrieved documents and scores.
        """
        if not self.vectorstore:
            return "Error: No documents have been ingested yet."

        k = top_k or self.config.top_k
        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=k)

        if not results:
            return f"No results found for query: '{query}'"

        formatted = []
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source", "unknown")
            formatted.append(
                f"[Result {i}] (relevance: {score:.3f}, source: {source})\n"
                f"{doc.page_content}"
            )

        return "\n\n---\n\n".join(formatted)


class AgenticRAG:
    """
    Agentic RAG: an AI agent with a semantic search tool.
    The agent decides when to search, can reformulate queries,
    and can search multiple times to find the best answer.
    """

    def __init__(self, config: Optional[AgenticRAGConfig] = None):
        self.config = config or AgenticRAGConfig()
        self.search_tool = SemanticSearchTool(self.config)
        self.llm = ChatOpenAI(
            model=self.config.agent_model,
            temperature=self.config.temperature,
        )

        # Create the tool function that the agent can call
        @tool
        def semantic_search(query: str) -> str:
            """Search the knowledge base for relevant information.
            Use this tool when you need to find specific facts, definitions,
            or details from the documents. You can call this multiple times
            with different queries to find the best information."""
            return self.search_tool.search(query)

        self.tools = [semantic_search]
        self.agent = self.llm.bind_tools(self.tools)

    def ingest_documents(self, documents: list[Document]) -> int:
        """Ingest documents into the knowledge base."""
        return self.search_tool.ingest(documents)

    async def query(self, question: str, max_iterations: int = 5) -> str:
        """
        Process a question using the agentic RAG approach.
        The agent can search multiple times and reformulate queries.

        Args:
            question: The user's question.
            max_iterations: Max tool-call iterations to prevent infinite loops.

        Returns:
            The agent's final answer.
        """
        system_prompt = (
            "You are a research assistant with access to a knowledge base. "
            "Use the semantic_search tool to find information before answering. "
            "If the first search doesn't return relevant results, try rephrasing "
            "your query or searching for related terms. "
            "Always ground your answers in the retrieved information. "
            "If you truly cannot find the answer after multiple searches, say so."
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question),
        ]

        for iteration in range(max_iterations):
            response = await self.agent.ainvoke(messages)
            messages.append(response)

            # If no tool calls, the agent is done
            if not response.tool_calls:
                return response.content

            # Process each tool call
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                print(f"  [Iteration {iteration + 1}] Agent calls: "
                      f"{tool_name}(query='{tool_args.get('query', '')}')")

                # Execute the tool
                for t in self.tools:
                    if t.name == tool_name:
                        result = t.invoke(tool_args)
                        break
                else:
                    result = f"Unknown tool: {tool_name}"

                # Add tool result to conversation
                messages.append(
                    ToolMessage(content=result, tool_call_id=tool_call["id"])
                )

        return messages[-1].content if messages else "Max iterations reached."


# --- Example usage ---

SAMPLE_DOCUMENTS = [
    Document(
        page_content=(
            "Retrieval-Augmented Generation (RAG) was introduced by Patrick Lewis "
            "et al. in their 2020 paper. It combines a retriever (typically a dense "
            "passage retriever) with a sequence-to-sequence generator. The retriever "
            "finds relevant passages from a knowledge source, and the generator "
            "produces answers conditioned on both the question and retrieved passages."
        ),
        metadata={"source": "rag_paper.md"},
    ),
    Document(
        page_content=(
            "Agentic RAG extends classic RAG by giving an AI agent control over "
            "the retrieval process. Instead of a fixed pipeline, the agent decides "
            "when to search, what queries to use, and whether the results are "
            "sufficient. This enables query reformulation, multi-step retrieval, "
            "and adaptive search strategies."
        ),
        metadata={"source": "agentic_rag.md"},
    ),
    Document(
        page_content=(
            "ChromaDB is an open-source embedding database designed for AI "
            "applications. It supports in-memory and persistent storage, "
            "automatic embedding generation, and metadata filtering. ChromaDB "
            "is commonly used with LangChain for building RAG pipelines."
        ),
        metadata={"source": "chromadb_docs.md"},
    ),
    Document(
        page_content=(
            "LangChain is a framework for developing applications powered by "
            "language models. It provides tools for building chains, agents, "
            "and retrieval systems. Key components include document loaders, "
            "text splitters, embedding models, vector stores, and agent toolkits."
        ),
        metadata={"source": "langchain_overview.md"},
    ),
    Document(
        page_content=(
            "Query reformulation is a technique where the search query is rewritten "
            "to improve retrieval results. Methods include HyDE (Hypothetical "
            "Document Embeddings), query expansion, step-back prompting, and "
            "multi-query retrieval. These techniques help bridge the vocabulary "
            "gap between user questions and document content."
        ),
        metadata={"source": "query_techniques.md"},
    ),
]


async def main():
    agent = AgenticRAG()
    agent.ingest_documents(SAMPLE_DOCUMENTS)

    questions = [
        "What is the difference between classic RAG and agentic RAG?",
        "Who created the RAG technique and what year was it published?",
        "What tools does LangChain provide for building retrieval systems?",
    ]

    for question in questions:
        print(f"\nQ: {question}")
        answer = await agent.query(question)
        print(f"A: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
