import streamlit as st
import pandas as pd
import json
import matplotlib.pyplot as plt
from backend.rag_pipeline import run_multi_model
from PyPDF2 import PdfReader

st.set_page_config(page_title="RAG AI Benchmark", layout="wide", initial_sidebar_state="expanded")

# --- CUSTOM CSS FOR MODERN UI ---
st.markdown("""
<style>
    /* Main Background & Fonts */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
        font-family: 'Inter', sans-serif;
    }
    
    /* Model Cards */
    .model-card {
        background-color: #1e2127;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        margin-bottom: 20px;
        border: 1px solid #333;
    }
    
    /* Highlights/Winners */
    .winner-highlight {
        background: linear-gradient(90deg, #1f2937, #111827);
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #3b82f6;
        margin-top: 10px;
        margin-bottom: 10px;
    }
    
    /* Hide some Streamlit defaults */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# History Tracking Initialization
if "history" not in st.session_state:
    st.session_state.history = []

# --- SIDEBAR (CONTROLS & INPUTS) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/8636/8636686.png", width=60) # placeholder icon
    st.title("Settings & Input")
    st.markdown("Configure your benchmark session.")
    st.divider()
    
    st.subheader("📄 Upload Context")
    uploaded_file = st.file_uploader(
        "Upload PDF or Text file (optional)",
        type=["pdf", "txt"],
        help="Upload custom data to bypass the default FAISS cache."
    )
    
    st.subheader("💬 Query")
    query = st.text_area("Enter your query:", height=100, placeholder="E.g. Explain how RAG systems use embeddings.")
    
    run_button = st.button("🚀 Run Analysis", use_container_width=True, type="primary")
    st.divider()
    st.caption("Powered by Local SLMs & FAISS")

# --- MAIN DASHBOARD HEADER ---
st.title("🚀 RAG Observability & Benchmark System")
st.markdown("""
<div style='color: #9ca3af; font-size: 1.1em; margin-bottom: 20px;'>
Evaluate multiple Small Language Models (Phi-3, Mistral, LLaMA-3) simultaneously against the same retrieved context. 
Analyze speed, hallucination rates, and confidence in a unified view.
</div>
""", unsafe_allow_html=True)

if run_button:
    if not query.strip():
        st.error("Please enter a query in the sidebar.")
        st.stop()
        
    # File handling
    document_text = None
    if uploaded_file:
        if uploaded_file.name.endswith(".txt"):
            document_text = uploaded_file.read().decode("utf-8")
        elif uploaded_file.name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            text = ""
            for page in reader.pages:
                text += page.extract_text()
            document_text = text
            
        with st.sidebar.expander("Preview DocumentText"):
            st.write(document_text[:200] + "...")
            
    # Execute Pipeline
    with st.spinner("Retrieving context and benchmarking models..."):
        results = run_multi_model(query=query, document_text=document_text)
        winners = results.get("winners", {})
        
        st.markdown("### 🏆 Benchmark Highlights")
        colA, colB, colC = st.columns(3)
        with colA:
            st.markdown(f"<div class='winner-highlight'><strong>🏅 Best Overall:</strong><br>{winners.get('overall', 'N/A').capitalize()}</div>", unsafe_allow_html=True)
        with colB:
            st.markdown(f"<div class='winner-highlight'><strong>⚡ Fastest:</strong><br>{winners.get('fastest', 'N/A').capitalize()}</div>", unsafe_allow_html=True)
        with colC:
            st.markdown(f"<div class='winner-highlight'><strong>🎯 Most Reliable:</strong><br>{winners.get('best_confidence', 'N/A').capitalize()}</div>", unsafe_allow_html=True)
            
        st.divider()
        
        # --- TABS LAYOUT ---
        tab1, tab2, tab3 = st.tabs(["💬 Responses", "📊 Metrics", "📄 Retrieved Context"])
        
        table_data = [] # Compute data for charts
        
        # --- TAB 1: RESPONSES ---
        with tab1:
            models_to_display = ["phi3", "mistral", "llama3"]
            cols = st.columns(3)
            
            for i, model_name in enumerate(models_to_display):
                if model_name in results:
                    m_data = results[model_name]
                    
                    m_time = m_data["timings"].get("generation_time", 0)
                    m_conf = m_data["confidence"]
                    m_conf_score = m_data["score"]
                    b_score = m_data.get("benchmark_score", 0)
                    rank = next((j + 1 for j, (m, s) in enumerate(results.get("ranking", [])) if m == model_name), "N/A")
                    
                    with cols[i]:
                        st.markdown(f"""
                        <div class='model-card'>
                            <h3 style='margin-top:0;'>🤖 {model_name.capitalize()}</h3>
                            <div style='display: flex; justify-content: space-between; margin-bottom: 10px; color: #9ca3af;'>
                                <span>⏱ {m_time:.1f}s</span>
                                <span>🎯 {m_conf} ({m_conf_score:.1f}/10)</span>
                            </div>
                            <hr style='border-color: #333; margin: 10px 0;'>
                            <div style='font-size: 0.95em;'>{m_data["answer"]}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    table_data.append({
                        "Model": model_name.capitalize(),
                        "Time (s)": round(m_time, 2),
                        "Confidence Status": m_conf,
                        "Confidence Score": m_conf_score,
                        "Benchmark": b_score,
                        "Rank": rank
                    })
        
        # --- TAB 2: METRICS & CHARTS ---
        with tab2:
            st.subheader("Performance Dashboard")
            if table_data:
                df = pd.DataFrame(table_data).sort_values(by="Rank")
                
                # Highlight styling
                def highlight_metrics(s):
                    fastest = df["Time (s)"].min()
                    best_score = df["Confidence Score"].max()
                    
                    styles = [''] * len(s)
                    if s.name == "Time (s)":
                        styles = ['background-color: rgba(16, 185, 129, 0.2);' if v == fastest else '' for v in s]
                    elif s.name == "Confidence Score":
                        styles = ['background-color: rgba(59, 130, 246, 0.2);' if v == best_score else '' for v in s]
                    return styles
                
                st.dataframe(df.style.apply(highlight_metrics), use_container_width=True, hide_index=True)
                
                # Visualizations
                st.markdown("#### Graphical Comparison")
                df_viz = pd.DataFrame(table_data)
                
                vcol1, vcol2 = st.columns(2)
                
                # Ensure Matplotlib styles match dark theme
                plt.style.use('dark_background')
                
                with vcol1:
                    fig1, ax1 = plt.subplots(figsize=(6, 4))
                    ax1.bar(df_viz["Model"], df_viz["Time (s)"], color='#3b82f6')
                    ax1.set_title("Generation Time (Lower is Better)")
                    ax1.set_ylabel("Seconds")
                    # Clean up aesthetics
                    ax1.spines['top'].set_visible(False)
                    ax1.spines['right'].set_visible(False)
                    st.pyplot(fig1)
                    
                with vcol2:
                    fig2, ax2 = plt.subplots(figsize=(6, 4))
                    ax2.bar(df_viz["Model"], df_viz["Confidence Score"], color='#10b981')
                    ax2.set_title("Confidence Score (Higher is Better)")
                    ax2.set_ylabel("Score (0-10)")
                    ax2.spines['top'].set_visible(False)
                    ax2.spines['right'].set_visible(False)
                    st.pyplot(fig2)

        # --- TAB 3: RETRIEVED CONTEXT ---
        with tab3:
            st.subheader("Shared Context")
            st.caption("All models generated their answers based exactly on the chunks retrieved below.")
            context_data = results["context"]
            
            st.markdown(f"**Data Source:** `{'User Upload' if context_data.get('data_source') == 'user' else 'Default Knowledge Base'}`")
            st.markdown(f"**Retrieval Latency:** `{context_data['observer'].timings['retrieval_time']:.4f}s`")
            
            with st.expander("🔍 View Raw Chunks", expanded=True):
                for i, (chunk, score) in enumerate(zip(context_data["chunks"], context_data["scores"])):
                    st.markdown(f"---")
                    st.markdown(f"**Chunk {i+1}** (Similarity: `{score:.4f}`)")
                    st.info(chunk)

        # --- EXPORT FOOTER ---
        st.divider()
        st.session_state.history.append({
            "query": query,
            "results": results,
            "table_data": table_data
        })
        
        # Serialize output
        export_data = dict(results)
        if "context" in export_data and "observer" in export_data["context"]:
            del export_data["context"]["observer"]
            
        st.download_button(
            label="💾 Download JSON Results",
            data=json.dumps(export_data, indent=4),
            file_name="benchmark_results.json",
            mime="application/json"
        )
