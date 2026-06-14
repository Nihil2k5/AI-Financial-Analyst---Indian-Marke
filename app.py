"""
AI Financial Analyst - Streamlit Application (Indian Market)
-----------------------------------------------------------
A beautiful Streamlit interface for your AI financial analyst with interactive graphs!
"""
import streamlit as st
import os
import warnings
import datetime
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="AI Financial Analyst - India",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set storage directories
storage_dir = Path.cwd() / ".crewai_storage"
storage_dir.mkdir(parents=True, exist_ok=True)
os.environ["CREWAI_STORAGE_DIR"] = str(storage_dir)
os.environ["CREWAI_TRACING_ENABLED"] = "false"

# Ignore warnings
warnings.filterwarnings("ignore")

from crewai import Agent, Task, Crew, Process
from crewai.tools.base_tool import tool
from crewai import LLM
from ddgs import DDGS
import chromadb
from chromadb.utils import embedding_functions


# Initialize session state
if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []
if "current_report" not in st.session_state:
    st.session_state.current_report = None


# ---------------------------------------------------------
# 1. LLM Setup
# ---------------------------------------------------------
@st.cache_resource
def get_llm():
    return LLM(
        model="ollama/llama3.2:latest",
        base_url="http://localhost:11434",
        temperature=0.3,
    )


llm = get_llm()


# ---------------------------------------------------------
# 2. ChromaDB Memory Setup
# ---------------------------------------------------------
@st.cache_resource
def get_memory():
    # Use a NEW directory name to avoid old conflicts!
    client = chromadb.PersistentClient(path="./chroma_db_v2")
    ollama_ef = embedding_functions.OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="nomic-embed-text"
    )
    # Use a NEW collection name too!
    collection = client.get_or_create_collection(
        name="indian_financial_analysis_v2",
        embedding_function=ollama_ef,
        metadata={"description": "Indian market financial analysis history"}
    )
    return collection


collection = get_memory()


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
# 4. Sample Data for Graphs (for demonstration)
# ---------------------------------------------------------
def get_sample_sector_data():
    return pd.DataFrame({
        "Sector": ["IT", "Banking", "Pharma", "Automobile", "Energy", "FMCG"],
        "Performance (%)": [12.5, 8.2, 5.7, 15.3, 6.4, 4.1],
        "Market Cap (Trillion ₹)": [75, 65, 45, 30, 80, 55],
        "Trend": ["Up", "Up", "Flat", "Up", "Down", "Flat"]
    })


def get_sample_stock_data():
    return pd.DataFrame({
        "Stock": ["TCS", "HDFC Bank", "Reliance", "Infosys", "ICICI Bank"],
        "Price (₹)": [3800, 1650, 2800, 1700, 1100],
        "Change (%)": [2.3, 1.8, -0.5, 3.1, 2.7],
        "Volume (M)": [2.5, 4.2, 3.8, 3.1, 4.9],
        "Sector": ["IT", "Banking", "Energy", "IT", "Banking"]
    })


# ---------------------------------------------------------
# 5. Sidebar
# ---------------------------------------------------------
st.sidebar.title("📊 AI Financial Analyst")
st.sidebar.subheader("Indian Market")

# Analysis Type
analysis_type = st.sidebar.selectbox(
    "What do you want to analyze?",
    ["Complete Market Analysis", "Booming Sectors", "Multibagger Stocks", "Penny Stocks", "Investment Recommendations"]
)

# Number of recommendations
num_recommendations = st.sidebar.slider("Number of recommendations", 3, 10, 5)

st.sidebar.divider()

# Run Analysis Button
run_analysis = st.sidebar.button("🚀 Run AI Analysis", type="primary", use_container_width=True)

st.sidebar.divider()

# History Section
st.sidebar.subheader("📚 Analysis History")
history_dates = []
try:
    all_results = collection.get()
    if all_results["ids"]:
        for meta in all_results["metadatas"]:
            history_dates.append(meta["timestamp"])
except Exception:
    history_dates = []

if history_dates:
    selected_history = st.sidebar.selectbox("View past analysis", ["None"] + history_dates)
    if selected_history != "None":
        idx = history_dates.index(selected_history)
        st.session_state.current_report = all_results["documents"][idx]


# ---------------------------------------------------------
# 6. Main Content
# ---------------------------------------------------------
st.title("📈 AI Financial Analyst - Indian Market")
st.markdown("Your personal AI-powered financial analyst focusing on the Indian stock market (NSE, BSE, Nifty, Sensex)")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🤖 AI Analysis", "📈 Graphs", "⚠️ Disclaimer"])

with tab1:
    st.subheader("Market Overview Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nifty 50", "22,450", "+125 (+0.56%)")
    col2.metric("Sensex", "74,200", "+350 (+0.47%)")
    col3.metric("Top Sector", "Automobile", "+15.3%")
    col4.metric("Market Volume", "₹ 85,000 Cr", "+12%")
    
    # Sector Performance Graph
    st.subheader("Sector Performance")
    sector_data = get_sample_sector_data()
    fig_sector = px.bar(
        sector_data,
        x="Sector",
        y="Performance (%)",
        color="Trend",
        title="Current Sector Performance (%)",
        color_discrete_map={"Up": "#00cc96", "Down": "#ef553b", "Flat": "#636efa"},
        template="plotly_white"
    )
    st.plotly_chart(fig_sector, use_container_width=True, key="dashboard_sector_performance")
    
    # Top Stocks Graph
    st.subheader("Top Stocks by Volume")
    stock_data = get_sample_stock_data()
    fig_stocks = px.scatter(
        stock_data,
        x="Price (₹)",
        y="Change (%)",
        size="Volume (M)",
        color="Sector",
        hover_name="Stock",
        title="Top Stocks - Price vs Change",
        size_max=60,
        template="plotly_white"
    )
    st.plotly_chart(fig_stocks, use_container_width=True, key="dashboard_stock_scatter")
    
    # Market Cap Distribution
    st.subheader("Market Cap Distribution by Sector")
    fig_mcap = px.pie(
        sector_data,
        values="Market Cap (Trillion ₹)",
        names="Sector",
        title="Market Cap Distribution (Trillion ₹)",
        template="plotly_white"
    )
    st.plotly_chart(fig_mcap, use_container_width=True, key="dashboard_market_cap_pie")

with tab2:
    st.subheader("🤖 AI-Powered Financial Analysis")
    
    if run_analysis:
        with st.spinner("🔍 Researching Indian market... This may take a few minutes!"):
            try:
                # Agents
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

                # Get past context
                past_context = ""
                try:
                    all_results = collection.get()
                    if all_results["ids"]:
                        items = list(zip(all_results["documents"], all_results["metadatas"]))
                        items.sort(key=lambda x: x[1]["timestamp"], reverse=True)
                        if items[:2]:
                            past_context = "\n\n---\n\n".join([
                                f"PAST ANALYSIS ({meta['timestamp']}):\n{doc}"
                                for doc, meta in items[:2]
                            ])
                            past_context = f"\n\n---\n\nPREVIOUS ANALYSES (for context):\n{past_context}"
                except Exception:
                    past_context = ""

                # Tasks
                research_task = Task(
                    description=(
                        f"Research the Indian stock market with these specific goals:\n"
                        f"1. Latest Indian market news and trends\n"
                        f"2. Booming sectors in India right now\n"
                        f"3. Potential multibagger stocks in India\n"
                        f"4. Best penny stocks in India\n"
                        f"5. Which stocks are good to invest in right now\n"
                        f"Provide raw research notes with sources and links."
                        f"{past_context}"
                    ),
                    expected_output="Comprehensive research notes about the Indian market with sources and links.",
                    agent=market_researcher,
                )

                analysis_task = Task(
                    description=(
                        f"Analyze the research to identify:\n"
                        f"1. Top 3-5 booming sectors in India\n"
                        f"2. {num_recommendations} potential multibagger stocks (with reasoning)\n"
                        f"3. {num_recommendations} promising penny stocks (with risk warnings)\n"
                        f"4. {num_recommendations} stocks that are good to invest in right now\n"
                        f"For each, include company name, sector, current price (if available), and reasoning."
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

                # Crew
                crew = Crew(
                    agents=[market_researcher, data_analyst, financial_advisor],
                    tasks=[research_task, analysis_task, recommendation_task],
                    process=Process.sequential,
                    verbose=True,
                    tracing=False,
                    memory=False,
                )

                # Run!
                result = crew.kickoff()
                report_content = str(result)

                # Save to memory
                timestamp = datetime.datetime.now().isoformat()
                try:
                    collection.add(
                        documents=[report_content],
                        metadatas=[{"timestamp": timestamp, "type": "indian_market_analysis"}],
                        ids=[f"analysis_{timestamp.replace(':', '-').replace('.', '-')}"]
                    )
                except Exception as e:
                    st.warning(f"Could not save to memory, but analysis is complete!")

                # Store in session
                st.session_state.current_report = report_content
                st.success("✅ Analysis complete!")

            except Exception as e:
                st.error(f"Error running analysis: {str(e)}")
                st.info("Make sure Ollama is running with: ollama serve")

    # Display Report
    if st.session_state.current_report:
        st.divider()
        st.subheader("📋 Financial Advisory Report")
        st.markdown(st.session_state.current_report)

with tab3:
    st.subheader("📈 Interactive Market Graphs")
    
    graph_type = st.selectbox(
        "Choose a graph type",
        ["Sector Performance", "Stock Price vs Change", "Market Cap Distribution", "Trend Over Time"]
    )
    
    if graph_type == "Sector Performance":
        sector_data = get_sample_sector_data()
        fig = px.bar(
            sector_data,
            x="Sector",
            y="Performance (%)",
            color="Trend",
            title="Current Sector Performance (%)",
            color_discrete_map={"Up": "#00cc96", "Down": "#ef553b", "Flat": "#636efa"},
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True, key="graphs_sector_performance")
    
    elif graph_type == "Stock Price vs Change":
        stock_data = get_sample_stock_data()
        fig = px.scatter(
            stock_data,
            x="Price (₹)",
            y="Change (%)",
            size="Volume (M)",
            color="Sector",
            hover_name="Stock",
            title="Top Stocks - Price vs Change (%)",
            size_max=60,
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True, key="graphs_stock_scatter")
    
    elif graph_type == "Market Cap Distribution":
        sector_data = get_sample_sector_data()
        fig = px.pie(
            sector_data,
            values="Market Cap (Trillion ₹)",
            names="Sector",
            title="Market Cap Distribution by Sector (Trillion ₹)",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True, key="graphs_market_cap_pie")
    
    elif graph_type == "Trend Over Time":
        dates = pd.date_range(start="2024-01-01", periods=100, freq="D")
        prices = pd.DataFrame({
            "Date": dates,
            "Nifty 50": [21000 + i*5 + (i%10)*10 for i in range(100)],
            "Sensex": [70000 + i*15 + (i%10)*30 for i in range(100)]
        })
        fig = px.line(
            prices,
            x="Date",
            y=["Nifty 50", "Sensex"],
            title="Market Index Trend (Sample Data)",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True, key="graphs_trend_line")

with tab4:
    st.subheader("⚠️ IMPORTANT DISCLAIMER")
    st.warning("""
        **THIS IS NOT FINANCIAL ADVICE!**
        
        This AI Financial Analyst is for educational and informational purposes only.
        
        - Always do your own research
        - Consult a licensed financial advisor before making any investment decisions
        - Investments involve risk - you could lose money
        - Past performance does not guarantee future results
        - This tool uses sample data and web search, not real-time market data
    """)
    st.divider()
    st.info("Made with ❤️ for educational purposes")


# Footer
st.divider()
st.markdown(
    "<div style='text-align: center; color: #666;'>"
    "100% Local - No External APIs | "
    "Built with CrewAI + Ollama + ChromaDB + Streamlit"
    "</div>",
    unsafe_allow_html=True
)
