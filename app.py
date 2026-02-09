import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set page configuration for a premium feel
st.set_page_config(
    page_title="Customer Segmenter Pro",
    page_icon="🛍️",
    layout="wide",
)

# Custom CSS for a professional, glassmorphism-inspired look
st.markdown("""
<style>
    /* Global background */
    [data-testid="stAppViewContainer"] {
        background-color: #000000 !important;
    }
    [data-testid="stHeader"] {
        background-color: rgba(0,0,0,0) !important;
    }
    [data-testid="stToolbar"] {
        right: 2rem;
    }

    /* Force all text to be visible on black background by default */
    h1, h2, h3, p, label, .stMarkdown {
        color: #ffffff !important;
    }

    .content-card {
        background-color: #ffffff !important;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        border: 4px solid #ff0000;
    }

    /* Override text inside white cards to be pure black */
    .content-card h1, .content-card h2, .content-card h3, 
    .content-card p, .content-card span, .content-card label,
    .content-card div, .content-card .stMarkdownContainer p {
        color: #000000 !important;
    }

    /* Specific fix for Streamlit widget labels */
    .content-card [data-testid="stWidgetLabel"] p {
        color: #000000 !important;
        font-weight: 900 !important;
        font-size: 1.1rem !important;
    }

    h1 {
        color: #ff0000 !important;
        text-align: center;
        font-size: 4rem !important;
        font-weight: 900 !important;
        text-transform: uppercase;
    }

    .stButton>button {
        background-color: #ff0000 !important;
        color: #ffffff !important;
        font-weight: 800 !important;
        border: none !important;
        width: 100% !important;
        padding: 1rem !important;
        font-size: 1.2rem !important;
        text-transform: uppercase !important;
    }

    .stButton>button:hover {
        background-color: #cc0000 !important;
        box-shadow: 0 0 20px #ff0000 !important;
    }
    .stat-box {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        border-left: 5px solid #3b82f6;
    }
</style>
""", unsafe_allow_html=True)

# Load the models
@st.cache_resource
def load_models():
    try:
        scaler = joblib.load('scaler.pkl')
        kmeans = joblib.load('kmeans.pkl')
        return scaler, kmeans
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

scaler, kmeans = load_models()

# Header Section
st.markdown("<h1>🛍️ Customer Segmenter AI</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #ffffff; font-size: 1.2rem; font-weight: bold; margin-bottom: 2.5rem;'>Leveraging K-Means Clustering to identify customer personas and spending patterns.</p>", unsafe_allow_html=True)

# Main Application Layout
col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.subheader("Input Customer Metrics")
    st.info("Enter the customer's financial profile below.")
    
    annual_income = st.number_input("Annual Income (k$)", min_value=1, max_value=200, value=50, step=1)
    spending_score = st.number_input("Spending Score (1-100)", min_value=1, max_value=100, value=50, step=1)
    
    predict_btn = st.button("Analyze Segment")

    if predict_btn:
        if scaler and kmeans:
            # Prepare data
            input_data = np.array([[annual_income, spending_score]])
            scaled_data = scaler.transform(input_data)
            
            # Predict
            cluster = kmeans.predict(scaled_data)[0]
            
            # Segment Details
            segments = {
                0: {"name": "Mid-Range / Average", "desc": "Customers with moderate income and moderate spending habits.", "color": "#fbbf24"},
                1: {"name": "Target / Power Spenders", "desc": "High earners who also spend heavily. Key focus for premium offers.", "color": "#10b981"},
                2: {"name": "High-Spenders / Impulsive", "desc": "Low earners but very high spenders. Influenced by trends.", "color": "#ef4444"},
                3: {"name": "Conservative / Savers", "desc": "High earners who are very cautious with their spending.", "color": "#3b82f6"},
                4: {"name": "Budget Conscious", "desc": "Lower income and lower spending. Price sensitive customers.", "color": "#6b7280"}
            }
            
            result = segments.get(cluster, {"name": f"Cluster {cluster}", "desc": "Segment analyzed.", "color": "#000000"})
            
            st.markdown(f"""
            <div class='content-card' style='border-top: 8px solid {result['color']}'>
                <h3 style='color: {result['color']}; margin-top: 0;'>Result: {result['name']}</h3>
                <p><b>Profile:</b> {result['desc']}</p>
                <div style='background: {result['color']}22; padding: 10px; border-radius: 8px;'>
                    <span style='font-size: 0.9rem; font-weight: bold;'>Segment ID: {cluster}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("Models not found. Please ensure kmeans.pkl and scaler.pkl are in the directory.")

with col2:
    st.subheader("Market Visualization")
    
    # Load dataset if available to show the context
    if os.path.exists('Mall_Customers.csv'):
        df = pd.read_csv('Mall_Customers.csv')
        
        # Prepare Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Re-fit/predict for visualization if not in CSV
        X_viz = df[['Annual Income (k$)', 'Spending Score (1-100)']]
        X_scaled_viz = scaler.transform(X_viz)
        df['Cluster'] = kmeans.predict(X_scaled_viz)
        
        # Palette for consistent colors
        palette = {0: "#fbbf24", 1: "#10b981", 2: "#ef4444", 3: "#3b82f6", 4: "#6b7280"}
        
        sns.scatterplot(
            data=df, 
            x='Annual Income (k$)', 
            y='Spending Score (1-100)', 
            hue='Cluster', 
            palette=palette,
            s=100,
            alpha=0.6,
            ax=ax
        )
        
        # Plot the new point
        if predict_btn:
            ax.scatter(annual_income, spending_score, color='black', s=800, marker='*', label='Current Customer', edgecolors='#ff0000', linewidth=3, zorder=5)
            ax.legend(prop={'size': 12, 'weight': 'bold'})

        ax.set_title("Current Market Segments", fontsize=14, fontweight='bold')
        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")
        plt.grid(True, linestyle='--', alpha=0.5)
        
        st.pyplot(fig)
    else:
        st.image("https://via.placeholder.com/800x500.png?text=Market+Visualization+Data+Missing")
        st.info("Mall_Customers.csv not found for background visualization.")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #9ca3af;'>© 2024 Customer Insights Engine | Data Driven Decision Making</p>", unsafe_allow_html=True)
