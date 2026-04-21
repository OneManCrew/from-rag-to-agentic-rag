import asyncio
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Optional, Any
from pathlib import Path

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.messages import (
    HumanMessage, SystemMessage, AIMessage, ToolMessage
)


# ============================================================
# Tool 1: Semantic Search (Vector Database)
# ============================================================

class SemanticSearchEngine:
    """Vector-based semantic search over a document knowledge base."""

    def __init__(
        self,
        collection_name: str = "search_kb",
        embedding_model: str = "text-embedding-3-small",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.collection_name = collection_name
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.vectorstore: Optional[Chroma] = None

    def ingest(self, documents: list[Document]) -> int:
        """Ingest documents into the vector store."""
        chunks = self.text_splitter.split_documents(documents)
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name=self.collection_name,
        )
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> str:
        """Search for relevant document chunks."""
        if not self.vectorstore:
            return "Error: No documents ingested."

        results = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=top_k
        )
        if not results:
            return f"No results found for: '{query}'"

        formatted = []
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source", "unknown")
            formatted.append(
                f"[Result {i}] (score: {score:.3f}, source: {source})\n"
                f"{doc.page_content}"
            )
        return "\n\n".join(formatted)


# ============================================================
# Tool 2: SQL Search (Structured Database)
# ============================================================

class SQLSearchEngine:
    """SQL-based search for querying structured data."""

    def __init__(self, db_path: str = ":memory:"):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._initialized = False

    def initialize_sample_data(self) -> None:
        """Create sample tables with data for demonstration."""
        cursor = self.conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                price REAL NOT NULL,
                stock INTEGER NOT NULL,
                description TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                tier TEXT NOT NULL,
                total_orders INTEGER DEFAULT 0
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER,
                product_id INTEGER,
                quantity INTEGER,
                total_price REAL,
                order_date TEXT,
                status TEXT,
                FOREIGN KEY (customer_id) REFERENCES customers(id),
                FOREIGN KEY (product_id) REFERENCES products(id)
            )
        """)

        # Sample data
        products = [
            (1, "GPU Server A100", "hardware", 15000.00, 23, "NVIDIA A100 80GB GPU server"),
            (2, "Vector DB License", "software", 500.00, 999, "Annual ChromaDB enterprise license"),
            (3, "LLM API Credits", "service", 100.00, 9999, "10K API calls for GPT-4o"),
            (4, "RAG Toolkit Pro", "software", 299.00, 500, "Enterprise RAG pipeline toolkit"),
            (5, "Embedding Server", "hardware", 8000.00, 15, "Dedicated text embedding server"),
        ]

        customers = [
            (1, "Acme Corp", "acme@example.com", "enterprise", 47),
            (2, "StartupX", "hello@startupx.io", "startup", 12),
            (3, "DataLabs", "info@datalabs.ai", "enterprise", 89),
            (4, "Solo Dev Mike", "mike@dev.com", "individual", 3),
        ]

        orders = [
            (1, 1, 1, 2, 30000.00, "2026-04-01", "delivered"),
            (2, 1, 3, 50, 5000.00, "2026-04-05", "delivered"),
            (3, 2, 4, 1, 299.00, "2026-04-10", "shipped"),
            (4, 3, 1, 5, 75000.00, "2026-04-12", "processing"),
            (5, 3, 2, 10, 5000.00, "2026-04-12", "processing"),
            (6, 4, 3, 1, 100.00, "2026-04-15", "delivered"),
        ]

        cursor.executemany(
            "INSERT OR IGNORE INTO products VALUES (?, ?, ?, ?, ?, ?)", products
        )
        cursor.executemany(
            "INSERT OR IGNORE INTO customers VALUES (?, ?, ?, ?, ?)", customers
        )
        cursor.executemany(
            "INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", orders
        )

        self.conn.commit()
        self._initialized = True

    def get_schema(self) -> str:
        """Return the database schema for the agent to understand the structure."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table'")
        schemas = [row[0] for row in cursor.fetchall() if row[0]]
        return "\n\n".join(schemas)

    def execute_query(self, sql: str) -> str:
        """
        Execute a SQL query and return formatted results.

        Args:
            sql: The SQL query to execute (SELECT only for safety).

        Returns:
            Formatted query results or error message.
        """
        # Safety: only allow SELECT queries
        if not sql.strip().upper().startswith("SELECT"):
            return "Error: Only SELECT queries are allowed for safety."

        try:
            cursor = self.conn.cursor()
            cursor.execute(sql)
            rows = cursor.fetchall()

            if not rows:
                return "Query returned no results."

            columns = [description[0] for description in cursor.description]
            results = []
            for row in rows:
                row_dict = dict(zip(columns, row))
                results.append(json.dumps(row_dict))

            return f"Columns: {columns}\n\n" + "\n".join(results)

        except Exception as e:
            return f"SQL Error: {str(e)}"


# ============================================================
# Tool 3: Web Search (Internet)
# ============================================================

class WebSearchEngine:
    """
    Web search simulation for demonstration.
    In production, replace with Tavily, Serper, or Brave Search API.
    """

    # Simulated web results for demonstration
    SIMULATED_RESULTS = {
        "rag": [
            {
                "title": "RAG vs Fine-tuning: When to Use What (2026 Guide)",
                "url": "https://example.com/rag-vs-finetuning",
                "snippet": (
                    "RAG is preferred when you need up-to-date information, "
                    "have a large and changing knowledge base, or need source "
                    "attribution. Fine-tuning is better for consistent style, "
                    "specialized reasoning, or offline deployment."
                ),
            },
            {
                "title": "State of RAG 2026: Trends and Best Practices",
                "url": "https://example.com/state-of-rag-2026",
                "snippet": (
                    "Key trends in RAG for 2026: agentic retrieval, multi-modal "
                    "RAG, graph-enhanced RAG, and self-correcting retrieval. "
                    "The industry is moving from naive RAG to sophisticated "
                    "retrieval orchestration with agent-based architectures."
                ),
            },
        ],
        "agent": [
            {
                "title": "AI Agents in Production: Lessons Learned",
                "url": "https://example.com/agents-production",
                "snippet": (
                    "Production AI agents require careful tool design, error "
                    "handling, and observability. The most common failure mode "
                    "is infinite loops caused by poor tool descriptions."
                ),
            },
        ],
        "langchain": [
            {
                "title": "LangChain v0.3: What's New",
                "url": "https://example.com/langchain-v03",
                "snippet": (
                    "LangChain v0.3 introduces improved tool calling, "
                    "native multi-agent support, and better streaming. "
                    "The new agent executor is 40% faster."
                ),
            },
        ],
    }

    def search(self, query: str) -> str:
        """
        Search the web for information.

        Args:
            query: The search query.

        Returns:
            Formatted web search results.

        Note:
            This is a simulation. In production, use:
            - Tavily API: tavily.com
            - Serper API: serper.dev
            - Brave Search API: api.search.brave.com
        """
        query_lower = query.lower()
        results = []

        for keyword, entries in self.SIMULATED_RESULTS.items():
            if keyword in query_lower:
                results.extend(entries)

        if not results:
            return f"No web results found for: '{query}'"

        formatted = []
        for i, result in enumerate(results, 1):
            formatted.append(
                f"[Web Result {i}]\n"
                f"Title: {result['title']}\n"
                f"URL: {result['url']}\n"
                f"Snippet: {result['snippet']}"
            )

        return "\n\n".join(formatted)


# ============================================================
# Search Agent: Equipped with all three search tools
# ============================================================

class SearchAgent:
    """
    Dedicated Search Agent with three tools:
    - Semantic search (vector database)
    - SQL search (structured data)
    - Web search (internet)

    Called by the Main Agent when it needs information.
    """

    def __init__(
        self,
        semantic_engine: SemanticSearchEngine,
        sql_engine: SQLSearchEngine,
        web_engine: WebSearchEngine,
        model: str = "gpt-4o",
    ):
        self.semantic_engine = semantic_engine
        self.sql_engine = sql_engine
        self.web_engine = web_engine
        self.llm = ChatOpenAI(model=model, temperature=0.0)

        # Define the tools
        @tool
        def semantic_search(query: str) -> str:
            """Search the knowledge base for relevant documents and information.
            Use this for conceptual questions, definitions, explanations,
            and any information stored in documents."""
            return self.semantic_engine.search(query)

        @tool
        def sql_search(query: str) -> str:
            """Execute a SQL query against the database to find structured data.
            Available tables: products (id, name, category, price, stock, description),
            customers (id, name, email, tier, total_orders),
            orders (id, customer_id, product_id, quantity, total_price, order_date, status).
            Only SELECT queries are allowed."""
            return self.sql_engine.execute_query(query)

        @tool
        def web_search(query: str) -> str:
            """Search the internet for current information, news, and external data.
            Use this when the knowledge base and database don't have the answer,
            or when the user asks about recent events or external topics."""
            return self.web_engine.search(query)

        self.tools = [semantic_search, sql_search, web_search]
        self.agent = self.llm.bind_tools(self.tools)

    async def search(self, request: str, max_iterations: int = 5) -> str:
        """
        Process a search request using available tools.

        Args:
            request: The information request from the Main Agent.
            max_iterations: Maximum tool-call iterations.

        Returns:
            Comprehensive search results with source attribution.
        """
        system_prompt = (
            "You are a specialized Search Agent. Your job is to find the most "
            "relevant and accurate information for the given request.\n\n"
            "You have three tools:\n"
            "1. semantic_search — for document/knowledge base queries\n"
            "2. sql_search — for structured data (products, customers, orders)\n"
            "3. web_search — for current events and external information\n\n"
            "Strategy:\n"
            "- Analyze the request to determine which tool(s) to use\n"
            "- For data/numbers questions, prefer sql_search\n"
            "- For conceptual/knowledge questions, prefer semantic_search\n"
            "- For current events or external info, use web_search\n"
            "- You may use multiple tools for comprehensive answers\n"
            "- If one tool gives poor results, try another or reformulate\n\n"
            "Return a clear, structured summary of what you found with sources."
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=request),
        ]

        for iteration in range(max_iterations):
            response = await self.agent.ainvoke(messages)
            messages.append(response)

            if not response.tool_calls:
                return response.content

            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                query_str = tool_args.get("query", "")

                print(f"    [SearchAgent] {tool_name}: {query_str[:80]}")

                for t in self.tools:
                    if t.name == tool_name:
                        result = t.invoke(tool_args)
                        break
                else:
                    result = f"Unknown tool: {tool_name}"

                messages.append(
                    ToolMessage(content=result, tool_call_id=tool_call["id"])
                )

        return "Search Agent: maximum iterations reached without conclusion."


# ============================================================
# Main Agent: User-facing agent that delegates to Search Agent
# ============================================================

class MainAgent:
    """
    User-facing Main Agent that handles conversations and delegates
    information retrieval to the Search Agent when needed.
    """

    def __init__(self, search_agent: SearchAgent, model: str = "gpt-4o"):
        self.search_agent = search_agent
        self.llm = ChatOpenAI(model=model, temperature=0.0)

        # The Main Agent's only tool: invoke the Search Agent
        @tool
        async def find_information(query: str) -> str:
            """Delegate an information retrieval request to the Search Agent.
            The Search Agent has access to a knowledge base, SQL database,
            and web search. Use this whenever you need facts, data, or
            information that you don't already know."""
            return await self.search_agent.search(query)

        self.tools = [find_information]
        self.agent = self.llm.bind_tools(self.tools)

    async def chat(self, user_message: str, max_iterations: int = 5) -> str:
        """
        Process a user message, delegating to Search Agent as needed.

        Args:
            user_message: The user's message or question.
            max_iterations: Maximum tool-call iterations.

        Returns:
            The agent's response.
        """
        system_prompt = (
            "You are a helpful AI assistant. You can have conversations, "
            "answer questions, and help with tasks.\n\n"
            "When you need information you don't have — such as specific facts, "
            "data from a database, or current information — use the "
            "find_information tool to delegate to the Search Agent.\n\n"
            "The Search Agent has access to:\n"
            "- A document knowledge base (semantic search)\n"
            "- A SQL database with products, customers, and orders\n"
            "- Web search for current information\n\n"
            "Guidelines:\n"
            "- Don't guess or make up facts — search for them\n"
            "- You can call find_information multiple times for complex questions\n"
            "- Synthesize information from the Search Agent into clear answers\n"
            "- Always attribute information sources when possible"
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
        ]

        for iteration in range(max_iterations):
            response = await self.agent.ainvoke(messages)
            messages.append(response)

            if not response.tool_calls:
                return response.content

            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                print(f"  [MainAgent] Delegating to SearchAgent: "
                      f"'{tool_args.get('query', '')[:80]}'")

                for t in self.tools:
                    if t.name == tool_name:
                        result = await t.ainvoke(tool_args)
                        break
                else:
                    result = f"Unknown tool: {tool_name}"

                messages.append(
                    ToolMessage(content=result, tool_call_id=tool_call["id"])
                )

        return "Maximum iterations reached."


# ============================================================
# System Setup and Demo
# ============================================================

KNOWLEDGE_BASE = [
    Document(
        page_content=(
            "Retrieval-Augmented Generation (RAG) combines information retrieval "
            "with text generation. The retriever finds relevant passages from a "
            "knowledge source, and the generator produces answers conditioned on "
            "both the question and retrieved passages. RAG was introduced by "
            "Lewis et al. in 2020."
        ),
        metadata={"source": "rag_overview.md"},
    ),
    Document(
        page_content=(
            "Agentic RAG gives an AI agent control over the retrieval process. "
            "Instead of a fixed pipeline, the agent decides when to search, "
            "what queries to use, and whether results are sufficient. This "
            "enables query reformulation, multi-step retrieval, and adaptive "
            "search strategies."
        ),
        metadata={"source": "agentic_rag.md"},
    ),
    Document(
        page_content=(
            "Multi-agent systems divide complex tasks among specialized agents. "
            "A main agent handles user interaction and reasoning, while worker "
            "agents handle specific capabilities like search, code execution, "
            "or data analysis. This separation of concerns improves reliability "
            "and allows each agent to be optimized for its role."
        ),
        metadata={"source": "multi_agent.md"},
    ),
    Document(
        page_content=(
            "Vector databases store embeddings and enable similarity search. "
            "Popular options include ChromaDB, Pinecone, Weaviate, Qdrant, "
            "and Milvus. Key considerations for choosing a vector database "
            "include scalability, filtering capabilities, deployment options, "
            "and integration with LLM frameworks."
        ),
        metadata={"source": "vector_dbs.md"},
    ),
    Document(
        page_content=(
            "SQL databases remain essential for structured data retrieval. "
            "When combined with natural language interfaces via LLMs, SQL "
            "databases enable agents to query business data, analytics, "
            "and transactional records using conversational language."
        ),
        metadata={"source": "sql_for_agents.md"},
    ),
]


async def main():
    # Initialize search engines
    semantic_engine = SemanticSearchEngine()
    semantic_engine.ingest(KNOWLEDGE_BASE)

    sql_engine = SQLSearchEngine()
    sql_engine.initialize_sample_data()

    web_engine = WebSearchEngine()

    # Create agents
    search_agent = SearchAgent(semantic_engine, sql_engine, web_engine)
    main_agent = MainAgent(search_agent)

    # Demo conversations
    questions = [
        # This will trigger semantic search
        "What is Agentic RAG and how does it differ from classic RAG?",

        # This will trigger SQL search
        "How many orders does DataLabs have and what's their total value?",

        # This will trigger web search
        "What are the latest trends in RAG for 2026?",

        # This will trigger multiple tools
        "I need a full report: what RAG products do we sell, how many orders "
        "have we received for them, and what are the industry trends?",
    ]

    for question in questions:
        print(f"\n{'='*60}")
        print(f"User: {question}")
        print(f"{'='*60}")
        answer = await main_agent.chat(question)
        print(f"\nAssistant: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
