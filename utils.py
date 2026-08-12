# utils.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
from sklearn.impute import SimpleImputer

def load_data(file_path='Pakistani_Diabetes_Dataset.csv'):
    """Load and clean the dataset"""
    try:
        df = pd.read_csv(file_path)
        
        # Clean column names
        df.columns = df.columns.str.strip()
        
        print(f"Dataset loaded successfully with shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Check for Outcome column
        if 'Outcome' not in df.columns:
            print("Warning: 'Outcome' column not found. Checking for alternative names...")
            # Try to find target column
            possible_targets = ['Outcome', 'Diabetes', 'target', 'class', 'diabetes', 'outcome']
            for col in possible_targets:
                if col in df.columns:
                    df = df.rename(columns={col: 'Outcome'})
                    print(f"Renamed column '{col}' to 'Outcome'")
                    break
        
        # Handle missing values
        if df.isnull().sum().any():
            print("Handling missing values...")
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            imputer = SimpleImputer(strategy='median')
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
        
        # Replace zeros in critical features where zero is invalid
        critical_features = ['BMI', 'A1c', 'B.S.R', 'HDL']
        for feature in critical_features:
            if feature in df.columns:
                # Check if there are zeros that should be replaced
                zero_count = (df[feature] == 0).sum()
                if zero_count > 0:
                    median_val = df[df[feature] > 0][feature].median()
                    df[feature] = df[feature].replace(0, median_val)
                    print(f"Replaced {zero_count} zeros in {feature} with median value {median_val}")
        
        # Fix extreme outliers in BMI (like 233.79)
        if 'BMI' in df.columns:
            outlier_count = (df['BMI'] > 100).sum()
            if outlier_count > 0:
                print(f"Found {outlier_count} extreme BMI values (>100). Replacing with median...")
                median_bmi = df[df['BMI'] <= 100]['BMI'].median()
                df.loc[df['BMI'] > 100, 'BMI'] = median_bmi
        
        print(f"Final dataset shape: {df.shape}")
        if 'Outcome' in df.columns:
            print(f"Diabetes cases: {df['Outcome'].sum()} out of {len(df)} ({df['Outcome'].mean()*100:.1f}%)")
        
        return df
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def preprocess_input(input_dict, scaler):
    """Preprocess user input for prediction"""
    try:
        # Define expected features in correct order (based on your dataset)
        expected_features = [
            'Age', 'Gender', 'Rgn', 'wt', 'BMI', 'wst', 'sys', 'dia',
            'his', 'A1c', 'B.S.R', 'vision', 'Exr', 'dipsia', 'uria',
            'Dur', 'neph', 'HDL'
        ]
        
        # Create input array
        input_array = []
        for feature in expected_features:
            if feature in input_dict:
                input_array.append(input_dict[feature])
            else:
                # Default values for missing features
                if feature == 'Age':
                    input_array.append(45)  # Default age
                elif feature == 'Gender':
                    input_array.append(1)  # Default: Male
                elif feature == 'BMI':
                    input_array.append(25.0)  # Default BMI
                elif feature == 'A1c':
                    input_array.append(5.7)  # Default A1c
                elif feature == 'B.S.R':
                    input_array.append(120.0)  # Default blood sugar
                elif feature == 'HDL':
                    input_array.append(50.0)  # Default HDL
                else:
                    input_array.append(0)  # Default for other features
        
        # Convert to numpy array
        input_array = np.array(input_array).reshape(1, -1)
        
        # Scale the input
        if scaler:
            input_scaled = scaler.transform(input_array)
            return input_scaled
        else:
            return input_array
            
    except Exception as e:
        print(f"Error in preprocess_input: {e}")
        return None

def get_feature_names(df):
    """Get feature names excluding the target"""
    if 'Outcome' in df.columns:
        return [col for col in df.columns if col != 'Outcome']
    else:
        print("Warning: 'Outcome' column not found in dataset")
        return df.columns.tolist()

def save_model(model, filename):
    """Save trained model"""
    try:
        joblib.dump(model, filename)
        print(f"Model saved as {filename}")
        return True
    except Exception as e:
        print(f"Error saving model: {e}")
        return False

def load_model(filename):
    """Load trained model"""
    try:
        model = joblib.load(filename)
        print(f"Model loaded from {filename}")
        return model
    except FileNotFoundError:
        print(f"Model file {filename} not found")
        return None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None