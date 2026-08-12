# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import sys
import os
import traceback

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import from local modules
try:
    from utils import load_data, preprocess_input, get_feature_names
    from models import train_models
    print("Successfully imported all modules")
except ImportError as e:
    st.error(f"Import error: {e}")
    st.info("Creating dummy functions...")
    
    # Create dummy functions if modules don't exist
    def load_data(file_path='Pakistani_Diabetes_Dataset.csv'):
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            df.columns = df.columns.str.strip()
            return df
        else:
            st.error(f"File {file_path} not found")
            return None
    
    def preprocess_input(input_dict, scaler):
        # Create a simple array from input dict
        if input_dict and scaler:
            values = list(input_dict.values())
            return np.array(values).reshape(1, -1)
        return None
    
    def get_feature_names(df):
        if df is not None:
            if 'Outcome' in df.columns:
                return [col for col in df.columns if col != 'Outcome']
            return df.columns.tolist()
        return []
    
    def train_models():
        return {}, {}, None, []

# Page configuration
st.set_page_config(
    page_title="Diabetes Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #A23B72;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #F8F9FA;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2E86AB;
        margin-bottom: 1.5rem;
    }
    .prediction-box {
        background-color: #E8F4F8;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin-top: 2rem;
        border: 2px solid #2E86AB;
    }
    .high-risk {
        color: #D32F2F;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .low-risk {
        color: #388E3C;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .stButton > button {
        background-color: #2E86AB;
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 5px;
        font-weight: bold;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #1A5A7A;
        color: white;
    }
    .stProgress > div > div > div {
        background-color: #2E86AB;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'model_results' not in st.session_state:
    st.session_state.model_results = {}
if 'df' not in st.session_state:
    st.session_state.df = None
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = []


def train_and_store_models():
    """Train models and keep the prediction state in one place."""
    models, results, scaler, feature_names = train_models()
    st.session_state.models = models
    st.session_state.scaler = scaler
    st.session_state.model_results = results
    st.session_state.feature_names = feature_names
    return results

# Sidebar
with st.sidebar:
    st.title("🩺 Diabetes Predictor")
    st.markdown("---")
    
    st.subheader("1. Data & Model Setup")
    
    # Load data button
    if st.button("📁 Load Dataset", use_container_width=True):
        with st.spinner("Loading dataset..."):
            try:
                df = load_data()
                if df is not None:
                    st.session_state.data_loaded = True
                    st.session_state.df = df
                    st.session_state.feature_names = get_feature_names(df)
                    st.success(f"✅ Loaded {len(df)} records with {len(df.columns)} columns")
                    st.info(f"Features: {', '.join(st.session_state.feature_names[:5])}...")
                else:
                    st.error("❌ Could not load dataset")
            except Exception as e:
                st.error(f"❌ Error loading data: {e}")
    
    # Train models button
    if st.button("🤖 Train All Models", type="primary", use_container_width=True):
        if not st.session_state.data_loaded:
            st.warning("Please load dataset first")
        else:
            with st.spinner("Training models... This may take a minute"):
                try:
                    results = train_and_store_models()
                    
                    if results:
                        best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
                        st.success(f"✅ Models trained successfully!")
                        st.info(f"🏆 Best model: **{best_model[0]}** (Accuracy: {best_model[1]['accuracy']:.2%})")
                    else:
                        st.warning("Models trained but no results returned")
                except Exception as e:
                    st.error(f"❌ Error training models: {e}")
                    st.error(traceback.format_exc())
    
    st.markdown("---")
    st.subheader("2. Model Selection")
    
    # Model selection dropdown
    model_options = [
        "Logistic Regression", "Naive Bayes", "Decision Tree",
        "K-Nearest Neighbors", "SVM (Linear)", "SVM (RBF)", "Random Forest"
    ]
    
    selected_model = st.selectbox(
        "Choose prediction model",
        model_options,
        index=5  # Default to SVM (RBF)
    )
    
    st.markdown("---")
    st.subheader("3. About")
    st.caption("This app predicts diabetes risk using machine learning algorithms.")
    st.caption("⚠️ For educational purposes only")

# Main content
st.markdown('<h1 class="main-header">🩺 Diabetes Risk Prediction System</h1>', unsafe_allow_html=True)

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "📊 Data Analysis", "🤖 Prediction", "📈 Model Performance"])

with tab1:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <h3>Welcome to the Diabetes Predictor</h3>
        <p>This application uses machine learning to predict diabetes risk based on clinical measurements from the Pakistani Diabetes Dataset.</p>
        
        <h4>📋 How to use:</h4>
        <ol>
            <li><b>Load Dataset:</b> Click the button in the sidebar</li>
            <li><b>Train Models:</b> Train all 7 machine learning algorithms</li>
            <li><b>Select Model:</b> Choose which algorithm to use for prediction</li>
            <li><b>Enter Data:</b> Go to the Prediction tab and enter patient information</li>
            <li><b>Get Results:</b> View the prediction and risk assessment</li>
        </ol>
        
        <h4>⚙️ Algorithms Available:</h4>
        <ul>
            <li>Logistic Regression</li>
            <li>Naive Bayes</li>
            <li>Decision Tree</li>
            <li>K-Nearest Neighbors</li>
            <li>SVM (Linear)</li>
            <li><b>SVM (RBF) - Recommended for medical data</b></li>
            <li>Random Forest</li>
        </ul>
        
        <h4>⚠️ Important Note:</h4>
        <p>This tool is for <b>educational and research purposes only</b>. It is not a substitute for professional medical advice, diagnosis, or treatment.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Quick stats
        if st.session_state.data_loaded and st.session_state.df is not None:
            df = st.session_state.df
            st.markdown('<div class="sub-header">📊 Dataset Stats</div>', unsafe_allow_html=True)
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Total Patients", len(df))
                if 'Outcome' in df.columns:
                    diabetic_count = df['Outcome'].sum()
                    st.metric("Diabetic Cases", diabetic_count)
            
            with col_b:
                st.metric("Features", len(st.session_state.feature_names))
                if 'Outcome' in df.columns:
                    percentage = (df['Outcome'].sum() / len(df) * 100) if len(df) > 0 else 0
                    st.metric("Diabetes Rate", f"{percentage:.1f}%")
        
        # System Status
        st.markdown('<div class="sub-header">🔧 System Status</div>', unsafe_allow_html=True)
        
        status_col1, status_col2 = st.columns(2)
        with status_col1:
            if st.session_state.data_loaded:
                st.success("✅ Data Loaded")
            else:
                st.warning("⚠️ Data Not Loaded")
        
        with status_col2:
            if st.session_state.models:
                st.success(f"✅ {len(st.session_state.models)} Models Trained")
            else:
                st.warning("⚠️ Models Not Trained")

with tab2:
    st.markdown('<div class="sub-header">📈 Data Exploration</div>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded or st.session_state.df is None:
        st.warning("Please load the dataset first from the sidebar")
    else:
        df = st.session_state.df
        
        # Show dataset
        with st.expander("🔍 View Dataset (First 100 rows)", expanded=True):
            st.dataframe(df.head(100), use_container_width=True)
            st.caption(f"Showing first 100 of {len(df)} records")
        
        # Basic statistics
        with st.expander("📊 Dataset Statistics"):
            st.write("**Numerical Features Summary:**")
            numeric_df = df.select_dtypes(include=[np.number])
            if not numeric_df.empty:
                st.dataframe(numeric_df.describe(), use_container_width=True)
            
            if 'Outcome' in df.columns:
                st.write("**Class Distribution:**")
                class_dist = df['Outcome'].value_counts()
                st.dataframe(class_dist, use_container_width=True)
        
        # Visualizations
        with st.expander("📈 Data Visualizations"):
            # Select feature for visualization
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if 'Outcome' in numeric_cols:
                numeric_cols.remove('Outcome')
            
            if numeric_cols:
                selected_feature = st.selectbox("Select feature to visualize", numeric_cols[:10])
                
                if selected_feature and 'Outcome' in df.columns:
                    # Create histogram
                    fig = px.histogram(df, x=selected_feature, color='Outcome',
                                      nbins=30, barmode='overlay',
                                      title=f'Distribution of {selected_feature} by Diabetes Status',
                                      color_discrete_map={0: 'blue', 1: 'red'},
                                      opacity=0.7)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show statistics by class
                    st.write(f"**Statistics for {selected_feature} by Diabetes Status:**")
                    stats_df = df.groupby('Outcome')[selected_feature].describe()
                    st.dataframe(stats_df, use_container_width=True)

with tab3:
    st.markdown('<div class="sub-header">🔍 Patient Information Input</div>', unsafe_allow_html=True)
    
    if not st.session_state.models or not st.session_state.scaler:
        st.warning("Please train models first from the sidebar")
        if st.button("Train Models Now"):
            with st.spinner("Training models... This may take a minute"):
                try:
                    results = train_and_store_models()
                    if results:
                        st.success("Models trained successfully")
                        st.rerun()
                    st.warning("Models trained but no results were returned")
                except Exception as e:
                    st.error(f"Error training models: {e}")
    else:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### 📋 Demographics")
            
            # Common features input
            age = st.slider("Age (years)", 12, 90, 45)
            gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
            weight = st.slider("Weight (kg)", 30, 150, 70)
            height = st.slider("Height (cm)", 100, 220, 170)
            
            # Calculate BMI
            if height > 0:
                bmi = weight / ((height/100) ** 2)
                st.metric("Calculated BMI", f"{bmi:.1f}")
            
            st.markdown("#### 🩺 Clinical Measurements")
            blood_sugar = st.number_input("Blood Sugar (B.S.R)", 70, 500, 120)
            a1c = st.number_input("HbA1c (%)", 4.0, 15.0, 5.7)
            sys_bp = st.number_input("Systolic BP", 90, 220, 120)
            dia_bp = st.number_input("Diastolic BP", 40, 130, 80)
            hdl = st.number_input("HDL Cholesterol", 30, 100, 50)
            waist = st.number_input("Waist Circumference (cm)", 28, 60, 35)
        
        with col2:
            st.markdown("#### 🏥 Symptoms & History")
            
            col_a, col_b = st.columns(2)
            with col_a:
                family_history = st.radio("Family History", ["No", "Yes"], key="fh")
                polydipsia = st.radio("Polydipsia (Excessive Thirst)", ["No", "Yes"], key="pd")
                polyuria = st.radio("Polyuria (Frequent Urination)", ["No", "Yes"], key="pu")
            
            with col_b:
                vision_problems = st.radio("Vision Problems", ["No", "Yes"], key="vp")
                nephropathy = st.radio("Nephropathy", ["No", "Yes"], key="np")
                exercise = st.slider("Exercise (minutes/day)", 0, 120, 30)
                duration = st.slider("Symptom Duration (months)", 0, 36, 0)
            
            # Region (if needed)
            region = st.radio("Region", ["Urban", "Rural"], horizontal=True, key="rg")
        
        # Prediction button
        if st.button("🚀 Predict Diabetes Risk", type="primary", use_container_width=True):
            # Prepare input dictionary
            input_dict = {
                'Age': age,
                'Gender': 1 if gender == "Male" else 0,
                'Rgn': 1 if region == "Urban" else 0,
                'wt': weight,
                'BMI': bmi,
                'wst': waist,
                'sys': sys_bp,
                'dia': dia_bp,
                'his': 1 if family_history == "Yes" else 0,
                'A1c': a1c,
                'B.S.R': blood_sugar,
                'vision': 1 if vision_problems == "Yes" else 0,
                'Exr': exercise,
                'dipsia': 1 if polydipsia == "Yes" else 0,
                'uria': 1 if polyuria == "Yes" else 0,
                'Dur': duration,
                'neph': 1 if nephropathy == "Yes" else 0,
                'HDL': hdl
            }
            
            try:
                # Preprocess input
                input_scaled = preprocess_input(input_dict, st.session_state.scaler)
                
                if input_scaled is None:
                    st.error("Failed to preprocess input data")
                    st.stop()  # Stop execution here                
                # Make prediction
                model = st.session_state.models.get(selected_model)
                if model:
                    prediction = model.predict(input_scaled)[0]
                    
                    # Get probabilities if available
                    if hasattr(model, 'predict_proba'):
                        probability = model.predict_proba(input_scaled)[0]
                    else:
                        probability = None
                    
                    # Display results
                    st.markdown("---")
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    
                    if prediction == 1:
                        st.markdown('<h2 class="high-risk">🛑 HIGH RISK: Diabetes Detected</h2>', unsafe_allow_html=True)
                        st.balloons()
                    else:
                        st.markdown('<h2 class="low-risk">✅ LOW RISK: No Diabetes Detected</h2>', unsafe_allow_html=True)
                    
                    if probability is not None:
                        risk_percentage = probability[1] * 100
                        st.metric("Confidence Level", f"{risk_percentage:.1f}%")
                        
                        # Progress bar
                        st.progress(int(risk_percentage))
                        
                        # Risk interpretation
                        if risk_percentage < 30:
                            st.info("**📈 Low Risk:** Maintain healthy lifestyle with regular checkups")
                            st.write("Recommendations: Balanced diet, regular exercise, annual checkup")
                        elif risk_percentage < 60:
                            st.warning("**⚠️ Moderate Risk:** Consider consultation with a healthcare provider")
                            st.write("Recommendations: Increase physical activity, monitor diet, regular blood tests every 6 months")
                        else:
                            st.error("**🚨 High Risk:** Immediate medical consultation recommended")
                            st.write("**Urgent Action:** Please consult a doctor for proper diagnosis and treatment plan")
                    
                    st.markdown(f"**Model Used:** {selected_model}")
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Show feature values
                    with st.expander("📋 View Input Values"):
                        feature_df = pd.DataFrame([input_dict])
                        st.dataframe(feature_df.T.rename(columns={0: 'Value'}), use_container_width=True)
                else:
                    st.error(f"Model '{selected_model}' not found in trained models")
            
            except Exception as e:
                st.error(f"Error in prediction: {str(e)}")
                st.error(traceback.format_exc())

with tab4:
    st.markdown('<div class="sub-header">📊 Model Performance Comparison</div>', unsafe_allow_html=True)
    
    if not st.session_state.model_results:
        st.warning("Please train models first to see performance comparison")
        if st.button("Train Models Now from this tab"):
            with st.spinner("Training models..."):
                try:
                    train_and_store_models()
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        # Create comparison table
        comparison_data = []
        for model_name, results in st.session_state.model_results.items():
            report = results.get('report', {})
            if 'weighted avg' in report:
                row = {
                    'Model': model_name,
                    'Accuracy': results.get('accuracy', 0),
                    'Precision': report['weighted avg']['precision'],
                    'Recall': report['weighted avg']['recall'],
                    'F1-Score': report['weighted avg']['f1-score'],
                    'ROC-AUC': results.get('roc_auc', 0)
                }
                comparison_data.append(row)
        
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            
            # Sort by accuracy
            comparison_df = comparison_df.sort_values('Accuracy', ascending=False).reset_index(drop=True)
            
            # Display table
            st.dataframe(
                comparison_df.style.format({
                    'Accuracy': '{:.3f}',
                    'Precision': '{:.3f}',
                    'Recall': '{:.3f}',
                    'F1-Score': '{:.3f}',
                    'ROC-AUC': '{:.3f}'
                }).background_gradient(subset=['Accuracy'], cmap='Blues'),
                use_container_width=True
            )
            
            # Best model
            best_model_row = comparison_df.iloc[0]
            st.success(f"🏆 **Best Model:** {best_model_row['Model']} with Accuracy: **{best_model_row['Accuracy']:.2%}**")
            
            # Create visualization
            fig = px.bar(comparison_df, x='Model', y='Accuracy',
                        title='Model Accuracy Comparison',
                        color='Accuracy',
                        color_continuous_scale='Viridis',
                        text='Accuracy')
            fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig.update_layout(xaxis_title='Model', yaxis_title='Accuracy', yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)
            
            # Model recommendations
            st.markdown("#### 🤔 Model Recommendations")
            
            best_model_name = best_model_row['Model']
            if best_model_name in ['SVM (RBF)', 'Random Forest']:
                st.info(f"""
                **✅ Recommendation:** Use **{best_model_name}** for predictions.
                
                **Why this model:**
                - Highest accuracy ({best_model_row['Accuracy']:.2%})
                - Good generalization capabilities
                - Handles non-linear relationships in medical data
                - Robust to outliers
                """)
            elif best_model_name == 'SVM (Linear)':
                st.info(f"""
                **📈 Current Best Model:** {best_model_name}
                
                **Accuracy:** {best_model_row['Accuracy']:.2%}
                
                **Note:** Linear SVM works well when relationships are linear. Consider trying SVM (RBF) for potentially better performance with complex medical data.
                """)
            else:
                st.info(f"""
                **📊 Current Best Model:** {best_model_name}
                
                **Accuracy:** {best_model_row['Accuracy']:.2%}
                
                **Tip:** Medical datasets often have complex relationships. Try **SVM (RBF)** or **Random Forest** which typically perform well with healthcare data.
                """)
        else:
            st.warning("No performance data available in results")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
<p>🩺 <b>Diabetes Predictor App</b> | Machine Learning Project | For educational and research purposes only</p>
<p>⚠️ <b>Disclaimer:</b> This tool is not a substitute for professional medical advice, diagnosis, or treatment</p>
</div>
""", unsafe_allow_html=True)
