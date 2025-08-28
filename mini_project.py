#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""Final.ipynb"""

# Chest X-Ray classification

# Install required packages
get_ipython().system('pip install kaggle scikit-learn xgboost tensorflow keras matplotlib seaborn pandas numpy pillow keras-tuner')

# Import necessary libraries
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                           confusion_matrix, classification_report, roc_curve, auc,
                           mean_squared_error, mean_absolute_error, r2_score)
import xgboost as xgb

# Deep Learning Libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Model # Added for functional API if using VGG16 base

# Keras Tuner for CNN hyperparameter tuning
import keras_tuner as kt

# Google Drive for saving/loading
from google.colab import drive
import joblib
import zipfile # Import zipfile for unzipping

print("All libraries imported successfully!")

# Global variables to store data and models
X_train, y_train, X_test, y_test, X_val, y_val = None, None, None, None, None, None
X_train_scaled, X_test_scaled, X_val_scaled = None, None, None
scaler = None

model_results = {}
model_histories = {}
tuned_models = {}
tuning_results = {}
evaluation_results = {}
tuned_evaluation_results = {}

# Google Drive path for saving/loading data and models
DRIVE_PATH = '/content/drive/MyDrive/saved data/' # Define your desired path

# Image parameters
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32

# CNN Hyperparameter Configuration (for display) - Keep for future use or reference if needed
cnn_hyperparameters_description = {
    'conv_1_filter': 'Number of filters in first conv layer',
    'conv_1_kernel': 'Kernel size for first conv layer',
    'conv_2_filter': 'Number of filters in second conv layer',
    'conv_2_kernel': 'Kernel size for second conv layer',
    'conv_3_block': 'Whether to include third conv block',
    'conv_3_filter': 'Number of filters in third conv layer',
    'dropout_1': 'Dropout rate after flatten',
    'dense_units': 'Number of units in first dense layer',
    'dense_2_layer': 'Whether to include second dense layer',
    'dense_2_units': 'Number of units in second dense layer',
    'dropout_2': 'Dropout rate for second dense layer',
    'learning_rate': 'Learning rate for optimizer'
}

# Hyperparameters for traditional ML models (for display)
hyperparameters_info = {
    'SVM': {
        'param_grid': {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto']
        },
        'default_params': {'C': 1.0, 'kernel': 'rbf', 'gamma': 'scale'},
        'descriptions': {
            'C': 'Regularization parameter',
            'kernel': 'Kernel type',
            'gamma': 'Kernel coefficient'
        }
    },
    'Random Forest': {
        'param_grid': {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10]
        },
        'default_params': {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2},
        'descriptions': {
            'n_estimators': 'Number of trees',
            'max_depth': 'Maximum depth of trees',
            'min_samples_split': 'Min samples to split node'
        }
    },
    'Logistic Regression': {
        'param_grid': {
            'C': [0.1, 1, 10],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga'] # saga supports l1 and l2, liblinear supports l1 and l2
        },
        'default_params': {'C': 1.0, 'penalty': 'l2', 'solver': 'lbfgs'},
        'descriptions': {
            'C': 'Inverse regularization strength',
            'penalty': 'Regularization type',
            'solver': 'Optimization algorithm'
        }
    },
    'XGBoost': {
        'param_grid': {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2]
        },
        'default_params': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.3},
        'descriptions': {
            'n_estimators': 'Number of boosting rounds',
            'max_depth': 'Maximum tree depth',
            'learning_rate': 'Step size shrinkage'
        }
    }
}

# Function to mount Google Drive
def mount_drive():
    print("\nAttempting to mount Google Drive...")
    try:
        drive.mount('/content/drive')
        os.makedirs(DRIVE_PATH, exist_ok=True)
        print(f"Google Drive mounted and directory '{DRIVE_PATH}' ensured.")
    except Exception as e:
        print(f"Error mounting Google Drive: {e}")
        print("Please ensure you authorize Google Drive access.")

# =============================================================================
# SECTION 1: DATA SETUP AND PREPROCESSING
# =============================================================================

def setup_and_load_data():
    global X_train, y_train, X_test, y_test, X_val, y_val, X_train_scaled, X_test_scaled, X_val_scaled, scaler
    print("\n" + "="*50)
    print("SECTION 1: DATA SETUP AND PREPROCESSING")
    print("="*50)

    mount_drive() # Ensure drive is mounted

    # Try to load preprocessed data from Google Drive
    data_loaded_from_drive = False
    try:
        if os.path.exists(os.path.join(DRIVE_PATH, 'X_train.npy')) and \
           os.path.exists(os.path.join(DRIVE_PATH, 'y_train.npy')) and \
           os.path.exists(os.path.join(DRIVE_PATH, 'X_test.npy')) and \
           os.path.exists(os.path.join(DRIVE_PATH, 'y_test.npy')) and \
           os.path.exists(os.path.join(DRIVE_PATH, 'X_val.npy')) and \
           os.path.exists(os.path.join(DRIVE_PATH, 'y_val.npy')) and \
           os.path.exists(os.path.join(DRIVE_PATH, 'scaler.pkl')):

            print("Attempting to load preprocessed data from Google Drive...")
            X_train = np.load(os.path.join(DRIVE_PATH, 'X_train.npy'))
            y_train = np.load(os.path.join(DRIVE_PATH, 'y_train.npy'))
            X_test = np.load(os.path.join(DRIVE_PATH, 'X_test.npy'))
            y_test = np.load(os.path.join(DRIVE_PATH, 'y_test.npy'))
            X_val = np.load(os.path.join(DRIVE_PATH, 'X_val.npy'))
            y_val = np.load(os.path.join(DRIVE_PATH, 'y_val.npy'))
            scaler = joblib.load(os.path.join(DRIVE_PATH, 'scaler.pkl'))

            # Re-scale features for traditional models if loaded
            def extract_features(images):
                features = []
                for img in images:
                    gray = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
                    mean_val = np.mean(gray)
                    std_val = np.std(gray)
                    min_val = np.min(gray)
                    max_val = np.max(gray)
                    hist, _ = np.histogram(gray.flatten(), bins=50, range=(0, 1))
                    hist = hist / np.sum(hist)
                    feature_vector = np.concatenate([[mean_val, std_val, min_val, max_val], hist])
                    features.append(feature_vector)
                return np.array(features)

            X_train_features = extract_features(X_train)
            X_test_features = extract_features(X_test)
            X_val_features = extract_features(X_val)
            X_train_scaled = scaler.transform(X_train_features)
            X_test_scaled = scaler.transform(X_test_features)
            X_val_scaled = scaler.transform(X_val_features)

            data_loaded_from_drive = True
            print("Preprocessed data loaded successfully from Google Drive.")

    except Exception as e:
        print(f"Could not load preprocessed data from Drive: {e}. Proceeding with fresh download and preprocessing.")

    if not data_loaded_from_drive:
        # Setup Kaggle API (You need to upload your kaggle.json file)
        try:
            from google.colab import files
            print("Please upload your kaggle.json file:")
            uploaded = files.upload()

            get_ipython().system('mkdir -p ~/.kaggle')
            get_ipython().system('cp kaggle.json ~/.kaggle/')
            get_ipython().system('chmod 600 ~/.kaggle/kaggle.json')

            # Download dataset
            get_ipython().system('kaggle datasets download -d paultimothymooney/chest-xray-pneumonia')

            # Unzip dataset
            # Using python's zipfile module for more robust unzipping
            with zipfile.ZipFile('chest-xray-pneumonia.zip', 'r') as zip_ref:
                zip_ref.extractall('/content')
            print("Dataset unzipped successfully.")

        except Exception as e:
            print(f"Automatic Kaggle setup failed: {e}. Manual setup might be required.")
            print("Please ensure kaggle.json is uploaded and dataset downloaded manually.")

        # Data paths
        train_dir = '/content/chest_xray/train'
        test_dir = '/content/chest_xray/test'
        val_dir = '/content/chest_xray/val'

        def load_and_preprocess_images(directory, target_size=(IMG_HEIGHT, IMG_WIDTH)):
            """Load and preprocess images from directory"""
            images = []
            labels = []

            for class_name in os.listdir(directory):
                class_path = os.path.join(directory, class_name)
                if os.path.isdir(class_path):
                    label = 1 if class_name == 'PNEUMONIA' else 0

                    for img_name in os.listdir(class_path):
                        try:
                            img_path = os.path.join(class_path, img_name)
                            img = Image.open(img_path).convert('RGB')
                            img = img.resize(target_size)
                            img_array = np.array(img) / 255.0  # Normalize
                            images.append(img_array)
                            labels.append(label)
                        except Exception as e:
                            print(f"Error loading {img_path}: {e}")

            return np.array(images), np.array(labels)

        print("Loading training data...")
        X_train, y_train = load_and_preprocess_images(train_dir)
        print(f"Training data shape: {X_train.shape}, Labels: {y_train.shape}")

        print("Loading test data...")
        X_test, y_test = load_and_preprocess_images(test_dir)
        print(f"Test data shape: {X_test.shape}, Labels: {y_test.shape}")

        print("Loading validation data...")
        X_val, y_val = load_and_preprocess_images(val_dir)
        print(f"Validation data shape: {X_val.shape}, Labels: {y_val.shape}")

        print("\nData Distribution:")
        print(f"Training - Normal: {np.sum(y_train == 0)}, Pneumonia: {np.sum(y_train == 1)}")
        print(f"Test - Normal: {np.sum(y_test == 0)}, Pneumonia: {np.sum(y_test == 1)}")
        print(f"Validation - Normal: {np.sum(y_val == 0)}, Pneumonia: {np.sum(y_val == 1)}")

        # Visualize data distribution in pie chart as requested
        labels = ['Normal', 'Pneumonia']
        train_counts = [np.sum(y_train == 0), np.sum(y_train == 1)]
        test_counts = [np.sum(y_test == 0), np.sum(y_test == 1)]
        val_counts = [np.sum(y_val == 0), np.sum(y_val == 1)]

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].pie(train_counts, labels=labels, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'lightcoral'])
        axes[0].set_title('Training Data Distribution')
        axes[1].pie(test_counts, labels=labels, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'lightcoral'])
        axes[1].set_title('Test Data Distribution')
        axes[2].pie(val_counts, labels=labels, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'lightcoral'])
        axes[2].set_title('Validation Data Distribution')
        plt.suptitle('Chest X-Ray Dataset Class Distribution')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()


        # Visualize sample images
        plt.figure(figsize=(15, 8))
        for i in range(8):
            plt.subplot(2, 4, i+1)
            plt.imshow(X_train[i])
            plt.title(f"{'Pneumonia' if y_train[i] == 1 else 'Normal'}")
            plt.axis('off')
        plt.suptitle('Sample Chest X-Ray Images')
        plt.tight_layout()
        plt.show()

        # Feature extraction for traditional ML models
        def extract_features(images):
            """Extract features from images for traditional ML models"""
            features = []
            for img in images:
                gray = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
                mean_val = np.mean(gray)
                std_val = np.std(gray)
                min_val = np.min(gray)
                max_val = np.max(gray)
                hist, _ = np.histogram(gray.flatten(), bins=50, range=(0, 1))
                hist = hist / np.sum(hist)
                feature_vector = np.concatenate([[mean_val, std_val, min_val, max_val], hist])
                features.append(feature_vector)
            return np.array(features)

        print("\nExtracting features for traditional ML models...")
        X_train_features = extract_features(X_train)
        X_test_features = extract_features(X_test)
        X_val_features = extract_features(X_val)

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_features)
        X_test_scaled = scaler.transform(X_test_features)
        X_val_scaled = scaler.transform(X_val_features)

        print(f"Feature shape after scaling: {X_train_scaled.shape}")
        print("Data setup and preprocessing complete.")
        print("Saving preprocessed data to Google Drive for future use...")
        np.save(os.path.join(DRIVE_PATH, 'X_train.npy'), X_train)
        np.save(os.path.join(DRIVE_PATH, 'y_train.npy'), y_train)
        np.save(os.path.join(DRIVE_PATH, 'X_test.npy'), X_test)
        np.save(os.path.join(DRIVE_PATH, 'y_test.npy'), y_test)
        np.save(os.path.join(DRIVE_PATH, 'X_val.npy'), X_val)
        np.save(os.path.join(DRIVE_PATH, 'y_val.npy'), y_val)
        joblib.dump(scaler, os.path.join(DRIVE_PATH, 'scaler.pkl'))
        print("Preprocessed data saved to Google Drive.")


# =============================================================================
# SECTION 3: CNN MODEL BUILD (Enhanced with Transfer Learning)
# =============================================================================

def create_enhanced_cnn_model(): # Renamed from create_baseline_cnn_model
    # Load VGG16 model pre-trained on ImageNet, excluding the top (classification) layers
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))

    # Freeze the layers of the base model so they are not trained
    for layer in base_model.layers:
        layer.trainable = False

    # Create the model using the functional API
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x) # Use GlobalAveragePooling2D
    x = layers.Dense(256, activation='relu')(x) # Additional dense layer
    x = layers.Dropout(0.5)(x) # Dropout for regularization
    predictions = layers.Dense(1, activation='sigmoid')(x) # Output layer for binary classification

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer=Adam(learning_rate=0.001), # Standard learning rate for initial transfer learning
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

# Callbacks for CNN training
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=0.0001)

# =============================================================================
# SECTION 4: MODEL DEFINITIONS AND TRAINING
# =============================================================================

def train_model(model_name):
    global model_results, model_histories
    if X_train is None:
        print("Data not loaded. Please load data first (Option 1).")
        return

    print(f"\n" + "="*50)
    print(f"TRAINING {model_name.upper()} MODEL")
    print("="*50)

    if model_name == 'cnn_baseline': # This option will now train the enhanced CNN
        enhanced_cnn_model = create_enhanced_cnn_model() # Call the enhanced model function
        print(enhanced_cnn_model.summary())
        history_enhanced_cnn = enhanced_cnn_model.fit(
            X_train, y_train,
            batch_size=BATCH_SIZE,
            epochs=10, # Increased epochs for enhanced CNN
            validation_data=(X_val, y_val),
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        y_pred = (enhanced_cnn_model.predict(X_test) > 0.5).astype(int).flatten()
        y_pred_proba = enhanced_cnn_model.predict(X_test).flatten()
        model_results['CNN_Enhanced'] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba, 'model': enhanced_cnn_model} # Changed key to CNN_Enhanced
        model_histories['CNN_Enhanced'] = history_enhanced_cnn # Changed key to CNN_Enhanced
        print(f"Enhanced CNN model trained and results stored.")

    elif model_name == 'svm':
        if X_train_scaled is None:
            print("Scaled features not available. Please ensure data is loaded and features extracted.")
            return
        svm_model = SVC(kernel='rbf', probability=True, random_state=42)
        svm_model.fit(X_train_scaled, y_train)
        y_pred = svm_model.predict(X_test_scaled)
        y_pred_proba = svm_model.predict_proba(X_test_scaled)[:, 1]
        model_results['SVM'] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba, 'model': svm_model}
        print(f"SVM model trained and results stored.")

    elif model_name == 'random forest':
        if X_train_scaled is None:
            print("Scaled features not available. Please ensure data is loaded and features extracted.")
            return
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train_scaled, y_train)
        y_pred = rf_model.predict(X_test_scaled)
        y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
        model_results['Random Forest'] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba, 'model': rf_model}
        print(f"Random Forest model trained and results stored.")

    elif model_name == 'logistic regression':
        if X_train_scaled is None:
            print("Scaled features not available. Please ensure data is loaded and features extracted.")
            return
        lr_model = LogisticRegression(random_state=42, max_iter=1000)
        lr_model.fit(X_train_scaled, y_train)
        y_pred = lr_model.predict(X_test_scaled)
        y_pred_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
        model_results['Logistic Regression'] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba, 'model': lr_model}
        print(f"Logistic Regression model trained and results stored.")

    elif model_name == 'xgboost':
        if X_train_scaled is None:
            print("Scaled features not available. Please ensure data is loaded and features extracted.")
            return
        xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
        xgb_model.fit(X_train_scaled, y_train)
        y_pred = xgb_model.predict(X_test_scaled)
        y_pred_proba = xgb_model.predict_proba(X_test_scaled)[:, 1]
        model_results['XGBoost'] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba, 'model': xgb_model}
        print(f"XGBoost model trained and results stored.")

    elif model_name == 'all':
        train_model('cnn_baseline') # This will now train the enhanced CNN
        train_model('svm')
        train_model('random forest')
        train_model('logistic regression')
        train_model('xgboost')
    else:
        print("Invalid model choice.")


# =============================================================================
# SECTION 5: MODEL EVALUATION AND COMPARISON (Initial)
# =============================================================================

def evaluate_model_performance(show_all_metrics=True):
    global evaluation_results
    if not model_results:
        print("No models have been trained yet. Please train models first (Option 2).")
        return
    if y_test is None:
        print("Test data not loaded. Please load data first (Option 1).")
        return

    print("\n" + "="*80)
    print("SECTION 5: MODEL EVALUATION AND COMPARISON")
    print("="*80)

    def evaluate_single_model(y_true, y_pred, y_pred_proba):
        """Evaluate model performance"""
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred_proba)
        mae = mean_absolute_error(y_true, y_pred_proba)
        r2 = r2_score(y_true, y_pred_proba)

        return {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'MSE': mse,
            'MAE': mae,
            'R-squared': r2
        }

    # Evaluate untuned traditional models and CNN_Enhanced (formerly Baseline)
    evaluation_results = {}
    for model_name, results in model_results.items():
        if model_name not in tuned_models and not model_name.endswith('_Tuned'): # Evaluate untuned models
            evaluation_results[model_name] = evaluate_single_model(
                y_test, results['y_pred'], results['y_pred_proba']
            )

    # Evaluate tuned models as well
    for model_name, tuned_model in tuned_models.items():
         if f'{model_name}_Tuned' in model_results:
            y_pred_tuned = model_results[f'{model_name}_Tuned']['y_pred']
            y_pred_proba_tuned = model_results[f'{model_name}_Tuned']['y_pred_proba']
            evaluation_results[f'{model_name}_Tuned'] = evaluate_single_model(
                y_test, y_pred_tuned, y_pred_proba_tuned
            )

    if evaluation_results:
        results_df = pd.DataFrame(evaluation_results).T
        print("\nMODEL PERFORMANCE RESULTS:")
        if show_all_metrics:
            print(results_df.round(4))
        else:
            # Show only classification metrics (Accuracy, Precision, Recall, F1-Score)
            print("\nClassification Metrics:")
            print(results_df[['Accuracy', 'Precision', 'Recall', 'F1-Score']].round(4))
            print("\nRegression-like Metrics:")
            print(results_df[['MSE', 'MAE', 'R-squared']].round(4))
    else:
        print("No models to evaluate. All models might be tuned or not trained.")

def compare_before_after_tuning():
    global evaluation_results, tuned_evaluation_results
    if not tuned_models:
        print("No traditional ML models have been tuned yet. Please tune models first (Option 3a).")
        return
    if not evaluation_results: # Ensure initial evaluation results are there
        print("Initial model evaluation results are not available. Please run model evaluation first.")
        return

    # Populate tuned_evaluation_results for comparison if not already done
    tuned_evaluation_results = {}
    for model_name, tuned_model in tuned_models.items():
         if f'{model_name}_Tuned' in model_results:
            y_pred_tuned = model_results[f'{model_name}_Tuned']['y_pred']
            y_pred_proba_tuned = model_results[f'{model_name}_Tuned']['y_pred_proba']
            tuned_evaluation_results[f'{model_name}_Tuned'] = {
                'Accuracy': accuracy_score(y_test, y_pred_tuned),
                'Precision': precision_score(y_test, y_pred_tuned),
                'Recall': recall_score(y_test, y_pred_tuned),
                'F1-Score': f1_score(y_test, y_pred_tuned),
                'MSE': mean_squared_error(y_test, y_pred_proba_tuned),
                'MAE': mean_absolute_error(y_test, y_pred_proba_tuned),
                'R-squared': r2_score(y_test, y_pred_proba_tuned)
            }


    print("\n" + "="*80)
    print("BEFORE vs AFTER HYPERPARAMETER TUNING COMPARISON (Traditional ML Models)")
    print("="*80)

    comparison_results = {}
    # Only compare traditional models
    for model_name in tuned_models.keys():
        if model_name in evaluation_results and f'{model_name}_Tuned' in tuned_evaluation_results:
            original_score = evaluation_results[model_name]['F1-Score']
            tuned_score = tuned_evaluation_results[f'{model_name}_Tuned']['F1-Score']
            comparison_results[model_name] = {
                'Before Tuning F1': original_score,
                'After Tuning F1': tuned_score,
                'Improvement F1': tuned_score - original_score
            }
    if comparison_results:
        comparison_df = pd.DataFrame(comparison_results).T
        print(comparison_df.round(4))
    else:
        print("No before/after tuning comparison available for traditional ML models.")

# =============================================================================
# SECTION 6: HYPERPARAMETER TUNING FOR TRADITIONAL ML MODELS
# =============================================================================

def tune_traditional_ml_models():
    global tuned_models, tuning_results, model_results
    if X_train_scaled is None:
        print("Scaled data not available. Please load data first (Option 1).")
        return

    print("\n" + "="*80)
    print("SECTION 6: HYPERPARAMETER TUNING FOR TRADITIONAL ML MODELS")
    print("="*80)

    # TRADITIONAL ML MODELS HYPERPARAMETER TUNING
    for model_name in ['SVM', 'Random Forest', 'Logistic Regression', 'XGBoost']:
        print(f"\nTuning {model_name}...")

        if model_name == 'SVM':
            base_model = SVC(probability=True, random_state=42)
        elif model_name == 'Random Forest':
            base_model = RandomForestClassifier(random_state=42)
        elif model_name == 'Logistic Regression':
            base_model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_name == 'XGBoost':
            base_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')

        grid_search = GridSearchCV(
            base_model,
            hyperparameters_info[model_name]['param_grid'],
            cv=3,
            scoring='f1',
            n_jobs=-1
        )
        grid_search.fit(X_train_scaled, y_train)

        tuned_models[model_name] = grid_search.best_estimator_
        tuning_results[model_name] = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'default_params': hyperparameters_info[model_name]['default_params']
        }
        # Store results for tuned models
        y_pred_tuned = tuned_models[model_name].predict(X_test_scaled)
        y_pred_proba_tuned = tuned_models[model_name].predict_proba(X_test_scaled)[:, 1]
        model_results[f'{model_name}_Tuned'] = {
            'y_pred': y_pred_tuned,
            'y_pred_proba': y_pred_proba_tuned,
            'model': tuned_models[model_name]
        }
        print(f"{model_name} tuning complete. Best F1-score: {grid_search.best_score_:.4f}")

    print("\nComprehensive Hyperparameter Tuning Results (Traditional ML Models):")
    tuning_table_data = []
    for model_name, params_info in hyperparameters_info.items():
        if model_name in tuning_results:
            for param, description in params_info['descriptions'].items():
                default_val = params_info['default_params'].get(param, 'N/A')
                range_val = str(params_info['param_grid'].get(param, 'N/A'))
                best_val = tuning_results[model_name]['best_params'].get(param, 'N/A')
                tuning_table_data.append({
                    'Algorithm': model_name,
                    'Hyperparameter': param,
                    'Description': description,
                    'Default Value': default_val,
                    'Search Range': range_val,
                    'Best Value': best_val
                })
    tuning_df = pd.DataFrame(tuning_table_data)
    print(tuning_df.to_string(index=False))
    print("Traditional ML model tuning complete.")

# =============================================================================
# SECTION 7: EVALUATE TUNED MODELS (Handled by evaluate_model_performance and compare_before_after_tuning)
# =============================================================================

# =============================================================================
# SECTION 8: DETAILED ANALYSIS OF BEST MODEL
# =============================================================================

def detailed_analysis_of_best_model():
    # Ensure all models are evaluated to find the best one
    if not model_results:
        print("No models have been trained yet. Please train models first (Option 2).")
        return
    if y_test is None:
        print("Test data not loaded. Please load data first (Option 1).")
        return

    # Re-run evaluation to ensure 'evaluation_results' is up-to-date and comprehensive
    # This will populate both untuned and tuned model evaluation results into 'evaluation_results'
    evaluate_model_performance(show_all_metrics=True) # Call with true to populate all metrics

    if not evaluation_results:
        print("No models to analyze.")
        return

    all_results_df = pd.DataFrame(evaluation_results).T
    if all_results_df.empty:
        print("No evaluation results to determine the best model.")
        return

    best_model_name = all_results_df['F1-Score'].idxmax()
    best_model_results = model_results[best_model_name] # Access from the raw model_results which holds y_pred, y_pred_proba, and the model object

    print(f"\n" + "="*80)
    print(f"DETAILED ANALYSIS OF BEST MODEL: {best_model_name}")
    print("="*80)

    # Confusion Matrix
    cm = confusion_matrix(y_test, best_model_results['y_pred'])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Pneumonia'], yticklabels=['Normal', 'Pneumonia'])
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, best_model_results['y_pred_proba'])
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {best_model_name}')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.show()

    # Classification Report
    print(f"\nClassification Report for {best_model_name}:")
    print(classification_report(y_test, best_model_results['y_pred']))

    # Model Summary (for Keras models)
    if hasattr(best_model_results['model'], 'summary') and callable(getattr(best_model_results['model'], 'summary')):
        print(f"\nModel Summary for {best_model_name}:")
        best_model_results['model'].summary()


# =============================================================================
# SECTION 9: COMPREHENSIVE VISUALIZATION
# =============================================================================

def comprehensive_visualization():
    if not evaluation_results:
        print("No models have been evaluated yet. Please train and evaluate models first.")
        return

    print("\n" + "="*80)
    print("SECTION 9: COMPREHENSIVE VISUALIZATION")
    print("="*80)

    # Ensure evaluation results are fresh
    evaluate_model_performance(show_all_metrics=True)
    if not evaluation_results:
        print("No evaluation results to visualize.")
        return

    results_df = pd.DataFrame(evaluation_results).T

    if results_df.empty:
        print("No models evaluated for visualization.")
        return

    # Bar chart for F1-Score comparison
    plt.figure(figsize=(12, 7))
    sns.barplot(x=results_df.index, y='F1-Score', data=results_df, palette='viridis')
    plt.title('F1-Score Comparison Across Models')
    plt.xlabel('Model')
    plt.ylabel('F1-Score')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()

    # ROC Curves for all models
    plt.figure(figsize=(10, 8))
    for model_name, results in model_results.items(): # Use model_results to get y_pred_proba for all models
        if 'y_pred_proba' in results:
            fpr, tpr, _ = roc_curve(y_test, results['y_pred_proba'])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve for All Models')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.show()

    # Learning Curves for CNN models
    if 'CNN_Enhanced' in model_histories: # Check for enhanced CNN
        history = model_histories['CNN_Enhanced']
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('CNN Enhanced Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('CNN Enhanced Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()
    else:
        print("No CNN training history available for learning curves.")

    print("Comprehensive visualization complete.")

# =============================================================================
# SECTION 10: SAVE AND LOAD RESULTS/MODELS
# =============================================================================

def save_results_and_models():
    print("\n" + "="*50)
    print("SECTION 10: SAVING RESULTS AND MODELS")
    print("="*50)

    if not os.path.exists(DRIVE_PATH):
        mount_drive() # Attempt to mount if not already mounted

    if not os.path.exists(DRIVE_PATH):
        print(f"Error: Drive path '{DRIVE_PATH}' is not accessible. Cannot save data.")
        return

    try:
        # Save global results dictionaries
        joblib.dump(model_results, os.path.join(DRIVE_PATH, 'model_results.pkl'))
        joblib.dump(model_histories, os.path.join(DRIVE_PATH, 'model_histories.pkl'))
        joblib.dump(tuned_models, os.path.join(DRIVE_PATH, 'tuned_models.pkl'))
        joblib.dump(tuning_results, os.path.join(DRIVE_PATH, 'tuning_results.pkl'))
        joblib.dump(evaluation_results, os.path.join(DRIVE_PATH, 'evaluation_results.pkl'))
        joblib.dump(tuned_evaluation_results, os.path.join(DRIVE_PATH, 'tuned_evaluation_results.pkl'))
        print("All results dictionaries saved successfully.")

        # Save individual models
        for name, data in model_results.items():
            if 'model' in data:
                model = data['model']
                if isinstance(model, (keras.Model, tf.keras.Model)):
                    model_path = os.path.join(DRIVE_PATH, f'{name}_model.h5')
                    model.save(model_path)
                    print(f"Keras model '{name}' saved to {model_path}")
                else: # Scikit-learn or XGBoost model
                    model_path = os.path.join(DRIVE_PATH, f'{name}_model.pkl')
                    joblib.dump(model, model_path)
                    print(f"ML model '{name}' saved to {model_path}")

        for name, model in tuned_models.items():
            if isinstance(model, (keras.Model, tf.keras.Model)):
                model_path = os.path.join(DRIVE_PATH, f'{name}_Tuned_model.h5')
                model.save(model_path)
                print(f"Keras tuned model '{name}' saved to {model_path}")
            else:
                model_path = os.path.join(DRIVE_PATH, f'{name}_Tuned_model.pkl')
                joblib.dump(model, model_path)
                print(f"ML tuned model '{name}' saved to {model_path}")

        print("All models saved successfully.")
    except Exception as e:
        print(f"Error saving results/models: {e}")

def load_models_and_data_from_drive():
    global model_results, model_histories, tuned_models, tuning_results, evaluation_results, tuned_evaluation_results
    global X_train, y_train, X_test, y_test, X_val, y_val, X_train_scaled, X_test_scaled, X_val_scaled, scaler

    print("\n" + "="*50)
    print("SECTION 10: LOADING RESULTS AND MODELS")
    print("="*50)

    mount_drive() # Ensure drive is mounted

    try:
        # Load global results dictionaries
        if os.path.exists(os.path.join(DRIVE_PATH, 'model_results.pkl')):
            model_results = joblib.load(os.path.join(DRIVE_PATH, 'model_results.pkl'))
            print("model_results loaded.")
        if os.path.exists(os.path.join(DRIVE_PATH, 'model_histories.pkl')):
            model_histories = joblib.load(os.path.join(DRIVE_PATH, 'model_histories.pkl'))
            print("model_histories loaded.")
        if os.path.exists(os.path.join(DRIVE_PATH, 'tuned_models.pkl')):
            tuned_models = joblib.load(os.path.join(DRIVE_PATH, 'tuned_models.pkl'))
            print("tuned_models loaded.")
        if os.path.exists(os.path.join(DRIVE_PATH, 'tuning_results.pkl')):
            tuning_results = joblib.load(os.path.join(DRIVE_PATH, 'tuning_results.pkl'))
            print("tuning_results loaded.")
        if os.path.exists(os.path.join(DRIVE_PATH, 'evaluation_results.pkl')):
            evaluation_results = joblib.load(os.path.join(DRIVE_PATH, 'evaluation_results.pkl'))
            print("evaluation_results loaded.")
        if os.path.exists(os.path.join(DRIVE_PATH, 'tuned_evaluation_results.pkl')):
            tuned_evaluation_results = joblib.load(os.path.join(DRIVE_PATH, 'tuned_evaluation_results.pkl'))
            print("tuned_evaluation_results loaded.")
        print("All results dictionaries loaded successfully.")

        # Load individual models back into model_results and tuned_models
        for name, data in list(model_results.items()): # Iterate over a copy as we modify
            if name.endswith('_Tuned'): # Tuned models are loaded separately
                continue
            model_path_h5 = os.path.join(DRIVE_PATH, f'{name}_model.h5')
            model_path_pkl = os.path.join(DRIVE_PATH, f'{name}_model.pkl')

            if os.path.exists(model_path_h5):
                model_results[name]['model'] = keras.models.load_model(model_path_h5)
                print(f"Keras model '{name}' loaded from {model_path_h5}")
            elif os.path.exists(model_path_pkl):
                model_results[name]['model'] = joblib.load(model_path_pkl)
                print(f"ML model '{name}' loaded from {model_path_pkl}")
            else:
                print(f"Warning: Model file for '{name}' not found. Skipping.")


        for name in list(tuned_models.keys()): # Iterate over a copy as we modify
            model_path_h5 = os.path.join(DRIVE_PATH, f'{name}_Tuned_model.h5')
            model_path_pkl = os.path.join(DRIVE_PATH, f'{name}_Tuned_model.pkl')

            if os.path.exists(model_path_h5):
                tuned_models[name] = keras.models.load_model(model_path_h5)
                # Also update model_results if it exists with the tuned model
                if f'{name}_Tuned' in model_results:
                    model_results[f'{name}_Tuned']['model'] = tuned_models[name]
                print(f"Keras tuned model '{name}' loaded from {model_path_h5}")
            elif os.path.exists(model_path_pkl):
                tuned_models[name] = joblib.load(model_path_pkl)
                # Also update model_results if it exists with the tuned model
                if f'{name}_Tuned' in model_results:
                    model_results[f'{name}_Tuned']['model'] = tuned_models[name]
                print(f"ML tuned model '{name}' loaded from {model_path_pkl}")
            else:
                print(f"Warning: Tuned model file for '{name}' not found. Skipping.")


        # Reload data related variables if they were saved (optional, usually re-extracted)
        # Assuming setup_and_load_data handles loading X_train, y_train etc.
        # This part ensures that if you load models, the data for prediction is available.
        if os.path.exists(os.path.join(DRIVE_PATH, 'X_train.npy')):
            X_train = np.load(os.path.join(DRIVE_PATH, 'X_train.npy'))
            y_train = np.load(os.path.join(DRIVE_PATH, 'y_train.npy'))
            X_test = np.load(os.path.join(DRIVE_PATH, 'X_test.npy'))
            y_test = np.load(os.path.join(DRIVE_PATH, 'y_test.npy'))
            X_val = np.load(os.path.join(DRIVE_PATH, 'X_val.npy'))
            y_val = np.load(os.path.join(DRIVE_PATH, 'y_val.npy'))
            scaler = joblib.load(os.path.join(DRIVE_PATH, 'scaler.pkl'))

            def extract_features(images): # Re-define to ensure it's available
                features = []
                for img in images:
                    gray = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
                    mean_val = np.mean(gray)
                    std_val = np.std(gray)
                    min_val = np.min(gray)
                    max_val = np.max(gray)
                    hist, _ = np.histogram(gray.flatten(), bins=50, range=(0, 1))
                    hist = hist / np.sum(hist)
                    feature_vector = np.concatenate([[mean_val, std_val, min_val, max_val], hist])
                    features.append(feature_vector)
                return np.array(features)

            X_train_features = extract_features(X_train)
            X_test_features = extract_features(X_test)
            X_val_features = extract_features(X_val)
            X_train_scaled = scaler.transform(X_train_features)
            X_test_scaled = scaler.transform(X_test_features)
            X_val_scaled = scaler.transform(X_val_features)
            print("Data (X_train, y_train, etc.) and scaler loaded from Drive.")

    except Exception as e:
        print(f"Error loading results/models from Drive: {e}")
    print("Loading models and data process complete.")


# =============================================================================
# SECTION 11: IMAGE PREDICTION (New section)
# =============================================================================

def predict_image():
    print("\n" + "="*50)
    print("SECTION 11: IMAGE PREDICTION")
    print("="*50)

    # Ensure data is loaded (especially X_test_scaled for traditional, X_test for CNN)
    if X_test is None:
        print("Test data not loaded. Please run 'Setup and Load Data' (Option 1) first.")
        return

    # Check if any model (especially CNN_Enhanced) is trained and available
    if 'CNN_Enhanced' not in model_results:
        print("Enhanced CNN model not found. Please train 'cnn_baseline' (Option 2) first.")
        return

    cnn_model = model_results['CNN_Enhanced']['model']
    if cnn_model is None:
        print("Enhanced CNN model is not loaded. Please ensure it's trained or loaded from Drive.")
        return

    # Get a single image from test set for prediction
    # You might want to let the user choose an image or upload one
    num_samples = 5 # Number of samples to predict
    indices = np.random.choice(len(X_test), num_samples, replace=False)

    for i, idx in enumerate(indices):
        img_array = X_test[idx]
        true_label = "Pneumonia" if y_test[idx] == 1 else "Normal"

        # Prepare image for CNN prediction (add batch dimension)
        img_for_cnn = np.expand_dims(img_array, axis=0)
        cnn_pred_proba = cnn_model.predict(img_for_cnn)[0][0]
        cnn_prediction = "Pneumonia" if cnn_pred_proba > 0.5 else "Normal"

        plt.figure(figsize=(6, 6))
        plt.imshow(img_array)
        plt.title(f"True: {true_label}\nCNN Prediction: {cnn_prediction} ({cnn_pred_proba:.2f})")
        plt.axis('off')
        plt.show()


# =============================================================================
# SECTION 12: FINAL SUMMARY AND RECOMMENDATIONS
# =============================================================================

def final_summary_and_recommendations():
    print("\n" + "="*50)
    print("SECTION 12: FINAL SUMMARY AND RECOMMENDATIONS")
    print("="*50)

    # Ensure evaluation results are up-to-date
    evaluate_model_performance(show_all_metrics=True)

    if not evaluation_results:
        print("No models have been evaluated. Please train and evaluate models first.")
        return

    results_df = pd.DataFrame(evaluation_results).T

    if results_df.empty:
        print("No evaluation results to provide a summary.")
        return

    print("\nSummary of Model Performance (F1-Score):")
    print(results_df['F1-Score'].sort_values(ascending=False).round(4))

    best_overall_model_name = results_df['F1-Score'].idxmax()
    best_overall_f1 = results_df['F1-Score'].max()

    print(f"\nOverall Best Performing Model: {best_overall_model_name} with F1-Score: {best_overall_f1:.4f}")

    print("\nRecommendations:")
    print("1. **Data Preprocessing:** Ensure the data loading and preprocessing steps (normalization, feature extraction) are robust and handle potential edge cases (e.g., corrupted images).")
    print("2. **Model Selection:** For image classification tasks like this, deep learning models (CNNs) generally offer superior performance, especially when utilizing transfer learning from pre-trained networks like VGG16.")
    print("3. **Hyperparameter Tuning:** Hyperparameter tuning (GridSearchCV for traditional ML, or KerasTuner for CNNs) is crucial for optimizing model performance.")
    print("4. **Addressing Imbalance:** The dataset might be imbalanced (more normal than pneumonia cases or vice-versa). Techniques like class weighting, oversampling (SMOTE), or undersampling can further improve model generalization, especially for the minority class.")
    print("5. **Ensemble Methods:** Combining predictions from multiple models (e.g., an ensemble of the best traditional ML model and the best CNN) can sometimes lead to even higher robustness and performance.")
    print("6. **Further CNN Enhancement:** Consider exploring more advanced CNN architectures (ResNet, Inception) or fine-tuning the pre-trained layers of VGG16 if more data is available and computational resources allow.")
    print("7. **Interpretability:** For medical applications, understanding *why* a model makes a certain prediction is critical. Techniques like Grad-CAM or LIME can be explored for model interpretability.")

# Main menu function
def main_menu():
    print("Welcome to Chest X-Ray Pneumonia Classification System!")
    while True:
        print("\n" + "="*50)
        print("MAIN MENU")
        print("="*50)
        print("1. Setup and Load Data")
        print("2. Train Model")
        print("3. Tune Traditional ML Models")
        print("4. Evaluate Model Performance")
        print("5. Analyze and Visualize Results")
        print("6. Save Results and Models")
        print("7. Final Summary and Recommendations")
        print("8. Load Models and Data from Google Drive") # Added new option
        print("9. Make Prediction on Sample Image") # Added new option
        print("10. Exit") # Updated exit option number

        choice = input("Enter your choice: ").strip()

        if choice == '1':
            setup_and_load_data()
        elif choice == '2':
            sub_choice = input("Enter 'a' for All Models or 'b' for Specific Model: ").strip().lower()
            if sub_choice == 'a':
                train_model('all')
            elif sub_choice == 'b':
                model_to_train = input("Enter model name (cnn_baseline, svm, random forest, logistic regression, xgboost): ").strip().lower()
                train_model(model_to_train)
            else:
                print("Invalid sub-choice.")
        elif choice == '3':
            tune_traditional_ml_models()
        elif choice == '4':
            sub_choice = input("Enter 'a' for All Metrics, 'b' for Before/After Tuning Comparison, or 'c'go back: ").strip().lower()
            if sub_choice == 'a':
                evaluate_model_performance(show_all_metrics=True)
            elif sub_choice == 'b':
                compare_before_after_tuning()
            elif sub_choice == 'c':
                continue
            else:
                print("Invalid sub-choice.")
        elif choice == '5':
            sub_choice = input("Enter 'a' for Detailed Analysis of Best Model, 'b' for Comprehensive Visualization, or 'c'go back: ").strip().lower()
            if sub_choice == 'a':
                detailed_analysis_of_best_model()
            elif sub_choice == 'b':
                comprehensive_visualization()
            elif sub_choice == 'c':
                continue
            else:
                print("Invalid sub-choice.")
        elif choice == '6':
            save_results_and_models()
        elif choice == '7':
            final_summary_and_recommendations()
        elif choice == '8':
            load_models_and_data_from_drive()
        elif choice == '9': # New prediction option
            predict_image()
        elif choice == '10': # Exit option number
            print("Exiting program.")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main_menu()

