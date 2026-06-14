"""
AI Financial Analyst - Indian Market
------------------------------------
A fully local, privacy-focused financial analyst using:
- CrewAI - Multi-agent workflow
- ChromaDB - Persistent memory
- Ollama - Local LLM and embeddings
- DuckDuckGo - Free web search
- yfinance - Stock market data

Features:
- Sector Analysis
- Best Penny Stocks
- Best Multibagger Stocks
- Investment Recommendations
- Memory of past analysis
"""
import os
import warnings
import datetime
from pathlib import Path

# Ignore warnings for cleaner output
warnings.filterwarnings("ignore", category=ResourceWarning)

# Set storage directories
storage_dir = Path.cwd() / ".crewai_storage"
storage_dir.mkdir(parents=True, exist_ok=True)
os.environ["CREWAI_STORAGE_DIR"] = str(storage_dir)
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import Agent, Task, Crew, Process
from crewai.tools.base_tool import tool
from crewai import LLM
from ddgs import DDGS
import chromadb
from chromadb.utils import embedding_functions


# ---------------------------------------------------------
# 1. LLM Setup (Local Ollama)
# ---------------------------------------------------------
llm = LLM(
    model="ollama/llama3.2:latest",
    base_url="http://localhost:11434",
    temperature=0.3,
)


# ---------------------------------------------------------
# 2. ChromaDB Memory Setup
# ---------------------------------------------------------
class ChromaMemory:
    def __init__(self, collection_name="indian_financial_analysis_v2", persist_dir="./chroma_db_v2"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.ollama_ef = embedding_functions.OllamaEmbeddingFunction(
            url="http://localhost:11434/api/embeddings",
            model_name="nomic-embed-text"
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.ollama_ef,
            metadata={"description": "Indian market financial analysis history"}
        )

    def add(self, content: str, metadata: dict = None):
        timestamp = datetime.datetime.now().isoformat()
        if metadata is None:
            metadata = {}
        metadata["timestamp"] = timestamp
        doc_id = f"analysis_{timestamp.replace(':', '-').replace('.', '-')}"
        self.collection.add(
            documents=[content],
            metadatas=[metadata],
            ids=[doc_id]
        )
        print(f"✓ Added to memory: {doc_id}")

    def get_recent(self, n: int = 3):
        all_results = self.collection.get()
        if not all_results["ids"]:
            return []
        items = list(zip(all_results["documents"], all_results["metadatas"]))
        items.sort(key=lambda x: x[1]["timestamp"], reverse=True)
        return items[:n]


# Initialize memory
try:
    memory = ChromaMemory()
except Exception as e:
    print("Warning: Could not initialize memory, running without it!")
    memory = None


# ---------------------------------------------------------
# 3. Tools
# ---------------------------------------------------------
@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the web for Indian market financial news, analysis, and data."""
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=5):
            results.append(
                f"Title: {r.get('title')}\n"
                f"Snippet: {r.get('body')}\n"
                f"URL: {r.get('href')}\n"
            )
    if not results:
        return "No results found."
    return "\n---\n".join(results)


# ---------------------------------------------------------
# 4. Agents
# ---------------------------------------------------------
market_researcher = Agent(
    role="Indian Market Researcher",
    goal="Find the latest news, trends, and data about the Indian stock market.",
    backstory=(
        "You are an expert researcher specializing in the Indian financial market (NSE, BSE, Nifty, Sensex). "
        "You gather the latest news, sector trends, and market data to provide a solid foundation for analysis."
    ),
    tools=[duckduckgo_search],
    llm=llm,
    verbose=True,
)

data_analyst = Agent(
    role="Indian Market Data Analyst",
    goal="Analyze market data to find booming sectors, multibagger stocks, penny stocks, and investment opportunities.",
    backstory=(
        "You are a seasoned financial analyst focusing on the Indian market. "
        "You analyze research to identify top sectors, potential multibaggers, promising penny stocks, "
        "and stocks that are good investments right now."
    ),
    llm=llm,
    verbose=True,
)

financial_advisor = Agent(
    role="Indian Financial Advisor",
    goal="Provide clear, actionable investment recommendations based on analysis.",
    backstory=(
        "You are a trusted financial advisor for Indian investors. "
        "You take the analysis and turn it into easy-to-understand investment advice with specific stock recommendations, "
        "risk levels, and reasoning."
    ),
    llm=llm,
    verbose=True,
)


# ---------------------------------------------------------
# 5. Tasks
# ---------------------------------------------------------
# Load past analysis for context
past_context = ""
try:
    if memory:
        past_analyses = memory.get_recent(2)
        if past_analyses:
            past_context = "\n\n---\n\n".join([
                f"PAST ANALYSIS ({meta['timestamp']}):\n{doc}"
                for doc, meta in past_analyses
            ])
            past_context = f"\n\n---\n\nPREVIOUS ANALYSES (for context):\n{past_context}"
except Exception:
    past_context = ""

research_task = Task(
    description=(
        "Research the Indian stock market with these specific goals:\n"
        "1. Latest Indian market news and trends\n"
        "2. Booming sectors in India right now\n"
        "3. Potential multibagger stocks in India\n"
        "4. Best penny stocks in India\n"
        "5. Which stocks are good to invest in right now\n"
        "Provide raw research notes with sources and links."
        f"{past_context}"
    ),
    expected_output="Comprehensive research notes about the Indian market with sources and links.",
    agent=market_researcher,
)

analysis_task = Task(
    description=(
        "Analyze the research to identify:\n"
        "1. Top 3-5 booming sectors in India\n"
        "2. 5-10 potential multibagger stocks (with reasoning)\n"
        "3. 5-10 promising penny stocks (with risk warnings)\n"
        "4. 5-10 stocks that are good to invest in right now\n"
        "For each, include company name, sector, current price (if available), and reasoning."
    ),
    expected_output="Structured analysis with sectors, multibaggers, penny stocks, and investment recommendations.",
    agent=data_analyst,
    context=[research_task],
)

recommendation_task = Task(
    description=(
        "Create a comprehensive financial advisory report for Indian investors with:\n"
        "1. Executive Summary (100 words)\n"
        "2. Booming Sectors (with why they're booming)\n"
        "3. Multibagger Recommendations (3-5 stocks with details)\n"
        "4. Penny Stock Picks (3-5 with risk warnings)\n"
        "5. Immediate Investment Recommendations (5 stocks with buy/hold/sell)\n"
        "6. Risk Disclaimer\n"
        "Make it clear, easy to read, and actionable."
    ),
    expected_output="A well-formatted financial advisory report for the Indian market.",
    agent=financial_advisor,
    context=[analysis_task],
)


# ---------------------------------------------------------
# 6. Crew
# ---------------------------------------------------------
crew = Crew(
    agents=[market_researcher, data_analyst, financial_advisor],
    tasks=[research_task, analysis_task, recommendation_task],
    process=Process.sequential,
    verbose=True,
    tracing=False,
    memory=False,
)


if __name__ == "__main__":
    print("="*80)
    print("📊 AI FINANCIAL ANALYST - INDIAN MARKET")
    print("="*80)
    try:
        if memory:
            past_list = memory.get_recent(2)
            if past_list:
                print(f"📚 Found {len(past_list)} past analysis(es) in memory!")
    except Exception:
        pass
    print()

    # Run the crew
    result = crew.kickoff()

    # Save the analysis to memory
    try:
        if memory:
            memory.add(
                content=str(result),
                metadata={"type": "indian_market_analysis"}
            )
    except Exception as e:
        print("Warning: Could not save to memory, but analysis is complete!")

    # Show the final report
    print("\n\n" + "="*80)
    print("📈 FINANCIAL ADVISORY REPORT")
    print("="*80)
    print(result)
    print("\n" + "="*80)
    print("⚠️ IMPORTANT DISCLAIMER: This is NOT financial advice! Always do your own research and consult a licensed financial advisor before making any investment decisions.")
    print("="*80)
