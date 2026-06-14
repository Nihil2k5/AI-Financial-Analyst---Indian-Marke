# AI Financial Analyst (Indian Market)

A beautiful, interactive, fully local AI-powered financial analyst for the Indian market using:
- **Streamlit** - Beautiful UI with interactive graphs!
- **CrewAI** - Multi-agent workflow
- **ChromaDB** - Persistent memory with embeddings
- **Ollama** - Local LLM and embeddings
- **Plotly** - Interactive graphs
- **DuckDuckGo** - Free web search

## Features

- 🎨 **Beautiful Streamlit UI** - Interactive dashboard with graphs!
- 📊 **Interactive Graphs** - Sector performance, stock prices, market caps!
- 🧠 **Persistent Memory**: ChromaDB for past analysis history
- 📈 **Market Analysis**: Sector analysis, multibagger stocks, penny stocks
- 🇮🇳 **Indian Focus**: NSE, BSE, Nifty, Sensex
- 💡 **Investment Recommendations**: Which stocks to invest now
- 💾 **100% Local**: No external APIs, no cloud services!

## Setup

### 1. Install Ollama
Follow the [Ollama installation guide](https://ollama.com/download) for your platform.

### 2. Pull Required Models
```bash
# Start Ollama (if not already running)
ollama serve

# Pull LLM model
ollama pull llama3.2

# Pull embedding model
ollama pull nomic-embed-text
```

### 3. Install Project Dependencies
```bash
pip install -r requirements.txt
```

## How to Run

### Streamlit App (Recommended!) 🎨
```bash
streamlit run app.py
```
This will open a beautiful browser interface with interactive graphs!

### Command Line Version
```bash
python main.py
```

## Project Structure

```
ai-finance/
├── app.py                # Streamlit application with interactive UI
├── main.py               # Command-line version
├── requirements.txt      # Dependencies list
├── README.md             # This file
├── chroma_db/            # ChromaDB memory (auto-created)
└── .crewai_storage/      # CrewAI internal storage (auto-created)
```

## What It Does

1. **Market Researcher**: Searches for latest Indian market news, sector trends
2. **Data Analyst**: Analyzes sectors, multibaggers, penny stocks
3. **Financial Advisor**: Gives specific investment recommendations
4. **Streamlit Dashboard**: Shows interactive graphs of market data

## Customization

Edit the files to change:
- Research topics
- Ollama models
- Number of recommendations
- Graph data
- UI appearance

## Screens (Streamlit App)

1. **Dashboard** - Market overview with graphs
2. **AI Analysis** - Run and view AI financial analysis
3. **Graphs** - Interactive market graphs
4. **Disclaimer** - Important legal disclaimer

---
**IMPORTANT DISCLAIMER**: This is NOT financial advice! Always do your own research and consult a licensed financial advisor before making any investment decisions. This tool is for educational and informational purposes only.
