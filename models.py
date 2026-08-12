# models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data():
    """Load and preprocess data"""
    try:
        # Import utils function
        from utils import load_data
        
        # Load data
        df = load_data()
        if df is None:
            raise ValueError("Failed to load data")
        
        # Check if Outcome column exists
        if 'Outcome' not in df.columns:
            raise ValueError("'Outcome' column not found in dataset")
        
        print("\nPreprocessing data...")
        
        # Separate features and target
        X = df.drop('Outcome', axis=1)
        y = df['Outcome']
        
        print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Testing set: {X_test.shape}")
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Save scaler
        joblib.dump(scaler, 'scaler.pkl')
        print("Scaler saved as scaler.pkl")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()
        
    except Exception as e:
        print(f"Error in load_and_preprocess_data: {e}")
        return None, None, None, None, None, None

def train_models():
    """Train all models"""
    print("=" * 60)
    print("STARTING MODEL TRAINING")
    print("=" * 60)
    
    X_train, X_test, y_train, y_test, scaler, feature_names = load_and_preprocess_data()
    
    if X_train is None:
        print("Failed to load and preprocess data")
        return {}, {}, None, []
    
    models = {}
    results = {}
    
    # 1. Logistic Regression
    print("\n1. Training Logistic Regression...")
    try:
        lr = LogisticRegression(max_iter=1000, random_state=42, solver='liblinear')
        lr.fit(X_train, y_train)
        models['Logistic Regression'] = lr
        
        y_pred = lr.predict(X_test)
        y_pred_proba = lr.predict_proba(X_test)[:, 1]
        
        results['Logistic Regression'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'report': classification_report(y_test, y_pred, output_dict=True),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        print(f"  Accuracy: {results['Logistic Regression']['accuracy']:.4f}")
    except Exception as e:
        print(f"  Error training Logistic Regression: {e}")
    
    # 2. Naive Bayes
    print("\n2. Training Naive Bayes...")
    try:
        nb = GaussianNB()
        nb.fit(X_train, y_train)
        models['Naive Bayes'] = nb
        
        y_pred = nb.predict(X_test)
        y_pred_proba = nb.predict_proba(X_test)[:, 1]
        
        results['Naive Bayes'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'report': classification_report(y_test, y_pred, output_dict=True),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        print(f"  Accuracy: {results['Naive Bayes']['accuracy']:.4f}")
    except Exception as e:
        print(f"  Error training Naive Bayes: {e}")
    
    # 3. Decision Tree
    print("\n3. Training Decision Tree...")
    try:
        dt = DecisionTreeClassifier(random_state=42, max_depth=10)
        dt.fit(X_train, y_train)
        models['Decision Tree'] = dt
        
        y_pred = dt.predict(X_test)
        y_pred_proba = dt.predict_proba(X_test)[:, 1]
        
        results['Decision Tree'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'report': classification_report(y_test, y_pred, output_dict=True),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        print(f"  Accuracy: {results['Decision Tree']['accuracy']:.4f}")
    except Exception as e:
        print(f"  Error training Decision Tree: {e}")
    
    # 4. K-Nearest Neighbors
    print("\n4. Training K-Nearest Neighbors...")
    try:
        knn = KNeighborsClassifier(n_neighbors=7)
        knn.fit(X_train, y_train)
        models['K-Nearest Neighbors'] = knn
        
        y_pred = knn.predict(X_test)
        y_pred_proba = knn.predict_proba(X_test)[:, 1]
        
        results['K-Nearest Neighbors'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'report': classification_report(y_test, y_pred, output_dict=True),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        print(f"  Accuracy: {results['K-Nearest Neighbors']['accuracy']:.4f}")
    except Exception as e:
        print(f"  Error training KNN: {e}")
    
    # 5. SVM (Linear) - Best for linear relationships
    print("\n5. Training SVM (Linear)...")
    try:
        svm_linear = SVC(kernel='linear', probability=True, random_state=42, C=1.0)
        svm_linear.fit(X_train, y_train)
        models['SVM (Linear)'] = svm_linear
        
        y_pred = svm_linear.predict(X_test)
        y_pred_proba = svm_linear.predict_proba(X_test)[:, 1]
        
        results['SVM (Linear)'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'report': classification_report(y_test, y_pred, output_dict=True),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        print(f"  Accuracy: {results['SVM (Linear)']['accuracy']:.4f}")
    except Exception as e:
        print(f"  Error training SVM Linear: {e}")
    
    # 6. SVM (RBF) - Best for non-linear relationships (usually best for medical data)
    print("\n6. Training SVM (RBF)...")
    try:
        svm_rbf = SVC(kernel='rbf', probability=True, random_state=42, C=10, gamma='scale')
        svm_rbf.fit(X_train, y_train)
        models['SVM (RBF)'] = svm_rbf
        
        y_pred = svm_rbf.predict(X_test)
        y_pred_proba = svm_rbf.predict_proba(X_test)[:, 1]
        
        results['SVM (RBF)'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'report': classification_report(y_test, y_pred, output_dict=True),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        print(f"  Accuracy: {results['SVM (RBF)']['accuracy']:.4f}")
    except Exception as e:
        print(f"  Error training SVM RBF: {e}")
    
    # 7. Random Forest - Ensemble method, usually very good
    print("\n7. Training Random Forest...")
    try:
        rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15)
        rf.fit(X_train, y_train)
        models['Random Forest'] = rf
        
        y_pred = rf.predict(X_test)
        y_pred_proba = rf.predict_proba(X_test)[:, 1]
        
        results['Random Forest'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'report': classification_report(y_test, y_pred, output_dict=True),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        print(f"  Accuracy: {results['Random Forest']['accuracy']:.4f}")
    except Exception as e:
        print(f"  Error training Random Forest: {e}")
    
    # Save all models
    print("\nSaving models...")
    for name, model in models.items():
        try:
            filename = f"{name.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_').lower()}.pkl"
            joblib.dump(model, filename)
            print(f"  Saved {name} as {filename}")
        except Exception as e:
            print(f"  Error saving {name}: {e}")
    
    # Find best model
    if results:
        best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
        # Keep console output ASCII-safe for Windows terminals using cp1252.
        print(f"\nBest Model: {best_model[0]} (Accuracy: {best_model[1]['accuracy']:.4f})")
    
    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETED")
    print("=" * 60)
    
    return models, results, scaler, feature_names
