"""
Credit Scoring Model
Objective: Predict creditworthiness using past financial data
Approach: Classification algorithms (Logistic Regression, Decision Trees, Random Forest)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, auc
)
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATASET GENERATION
# ============================================================================

def generate_credit_data(n_samples=1000, random_state=42):
    """
    Generate synthetic credit scoring dataset
    Features:
    - age: Customer age (20-70)
    - income: Annual income (20k-200k)
    - employment_years: Years in current employment (0-40)
    - debt_ratio: Total debt / income ratio (0-2)
    - credit_utilization: % of credit used (0-100)
    - payment_history_score: Payment punctuality score (0-100)
    - num_credit_accounts: Number of active credit accounts (0-15)
    - missed_payments: Number of missed payments (0-24)
    - loan_to_income: Loan amount / income ratio (0-5)
    """
    np.random.seed(random_state)
    
    n = n_samples
    data = {
        'age': np.random.randint(20, 71, n),
        'income': np.random.uniform(20000, 200000, n),
        'employment_years': np.random.uniform(0, 40, n),
        'debt_ratio': np.random.uniform(0, 2, n),
        'credit_utilization': np.random.uniform(0, 100, n),
        'payment_history_score': np.random.uniform(0, 100, n),
        'num_credit_accounts': np.random.randint(0, 16, n),
        'missed_payments': np.random.randint(0, 25, n),
        'loan_to_income': np.random.uniform(0, 5, n)
    }
    
    df = pd.DataFrame(data)
    
    # Generate target variable based on features (creditworthiness)
    # Good credit = 1, Bad credit = 0
    probability = (
        (df['payment_history_score'] / 100) * 0.3 +
        (1 - df['debt_ratio'] / 2) * 0.2 +
        (df['employment_years'] / 40) * 0.2 +
        (df['income'] / 200000) * 0.15 +
        (1 - df['missed_payments'] / 24) * 0.15
    )
    
    # Add some randomness
    probability = np.clip(probability + np.random.normal(0, 0.1, n), 0, 1)
    df['credit_approval'] = (probability > 0.5).astype(int)
    
    return df

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """
    Perform feature engineering on the dataset
    """
    df_engineered = df.copy()
    
    # Derived features
    df_engineered['debt_to_income'] = df_engineered['debt_ratio'] / (df_engineered['income'] / 100000)
    df_engineered['financial_responsibility'] = (
        (df_engineered['payment_history_score'] / 100) * 
        (1 - df_engineered['missed_payments'] / 24)
    )
    df_engineered['credit_age_ratio'] = (
        df_engineered['num_credit_accounts'] / (df_engineered['age'] + 1)
    )
    df_engineered['income_bracket'] = pd.cut(
        df_engineered['income'],
        bins=[0, 50000, 100000, 150000, 200000],
        labels=[0, 1, 2, 3]
    ).astype(int)
    
    # Interaction features
    df_engineered['experience_income_interaction'] = (
        (df_engineered['employment_years'] / 40) * 
        (df_engineered['income'] / 200000)
    )
    
    return df_engineered

# ============================================================================
# 3. DATA PREPROCESSING
# ============================================================================

def preprocess_data(df, target_col='credit_approval', test_size=0.2, random_state=42):
    """
    Prepare data for model training
    """
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame for interpretability
    feature_names = X_train.columns
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

# ============================================================================
# 4. MODEL TRAINING
# ============================================================================

def train_models(X_train, X_test, y_train, y_test):
    """
    Train multiple classification models
    """
    models = {}
    
    # 1. Logistic Regression
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    models['Logistic Regression'] = lr_model
    
    # 2. Decision Tree
    print("Training Decision Tree...")
    dt_model = DecisionTreeClassifier(max_depth=10, random_state=42)
    dt_model.fit(X_train, y_train)
    models['Decision Tree'] = dt_model
    
    # 3. Random Forest
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
    rf_model.fit(X_train, y_train)
    models['Random Forest'] = rf_model
    
    return models

# ============================================================================
# 5. MODEL EVALUATION
# ============================================================================

def evaluate_models(models, X_test, y_test):
    """
    Evaluate all models with multiple metrics
    """
    results = []
    
    for model_name, model in models.items():
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        accuracy = model.score(X_test, y_test)
        
        results.append({
            'Model': model_name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc
        })
        
        print(f"\n{model_name} Performance:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {roc_auc:.4f}")
        print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    return pd.DataFrame(results)

# ============================================================================
# 6. VISUALIZATION
# ============================================================================

def plot_model_comparison(results, models, X_test, y_test):
    """
    Create comprehensive visualizations
    """
    # 1. Metrics Comparison Bar Chart
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(results))
    width = 0.15
    
    for i, metric in enumerate(metrics):
        ax.bar(x + i*width, results[metric], width, label=metric)
    
    ax.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results['Model'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: model_comparison.png")
    plt.show()
    
    # 2. ROC Curves
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for model_name, model in models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.4f})', linewidth=2)
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: roc_curves.png")
    plt.show()
    
    # 3. Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, (model_name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   cbar=False, xticklabels=['Bad', 'Good'], yticklabels=['Bad', 'Good'])
        axes[idx].set_title(f'{model_name}', fontweight='bold')
        axes[idx].set_ylabel('Actual', fontweight='bold')
        axes[idx].set_xlabel('Predicted', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: confusion_matrices.png")
    plt.show()

# ============================================================================
# 7. FEATURE IMPORTANCE
# ============================================================================

def plot_feature_importance(models, feature_names):
    """
    Plot feature importance for tree-based models
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Decision Tree
    dt_importances = models['Decision Tree'].feature_importances_
    dt_indices = np.argsort(dt_importances)[-10:]
    axes[0].barh(range(len(dt_indices)), dt_importances[dt_indices])
    axes[0].set_yticks(range(len(dt_indices)))
    axes[0].set_yticklabels([feature_names[i] for i in dt_indices])
    axes[0].set_xlabel('Importance', fontweight='bold')
    axes[0].set_title('Decision Tree - Top 10 Features', fontweight='bold')
    axes[0].grid(axis='x', alpha=0.3)
    
    # Random Forest
    rf_importances = models['Random Forest'].feature_importances_
    rf_indices = np.argsort(rf_importances)[-10:]
    axes[1].barh(range(len(rf_indices)), rf_importances[rf_indices])
    axes[1].set_yticks(range(len(rf_indices)))
    axes[1].set_yticklabels([feature_names[i] for i in rf_indices])
    axes[1].set_xlabel('Importance', fontweight='bold')
    axes[1].set_title('Random Forest - Top 10 Features', fontweight='bold')
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: feature_importance.png")
    plt.show()

# ============================================================================
# 8. MAIN PIPELINE
# ============================================================================

def main():
    """
    Execute complete credit scoring model pipeline
    """
    print("=" * 70)
    print("CREDIT SCORING MODEL - COMPLETE PIPELINE")
    print("=" * 70)
    
    # Step 1: Generate data
    print("\n[1/7] Generating synthetic credit dataset...")
    df = generate_credit_data(n_samples=1000)
    print(f"     Dataset shape: {df.shape}")
    print(f"     Target distribution:\n{df['credit_approval'].value_counts()}")
    print(f"\n     Dataset preview:\n{df.head()}")
    
    # Step 2: Feature Engineering
    print("\n[2/7] Performing feature engineering...")
    df_engineered = engineer_features(df)
    print(f"     Engineered features: {df_engineered.shape[1] - df.shape[1]} new features created")
    print(f"     New features: debt_to_income, financial_responsibility, credit_age_ratio, income_bracket, experience_income_interaction")
    
    # Step 3: Preprocessing
    print("\n[3/7] Preprocessing and scaling data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df_engineered)
    print(f"     Training set size: {X_train.shape[0]}")
    print(f"     Test set size: {X_test.shape[0]}")
    print(f"     Number of features: {X_train.shape[1]}")
    
    # Step 4: Model Training
    print("\n[4/7] Training classification models...")
    models = train_models(X_train, X_test, y_train, y_test)
    
    # Step 5: Model Evaluation
    print("\n[5/7] Evaluating models...")
    results = evaluate_models(models, X_test, y_test)
    print(f"\n{results.to_string()}")
    
    # Step 6: Visualizations
    print("\n[6/7] Creating visualizations...")
    plot_model_comparison(results, models, X_test, y_test)
    plot_feature_importance(models, X_train.columns)
    
    # Step 7: Summary
    print("\n[7/7] Pipeline completed!")
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    best_model = results.loc[results['ROC-AUC'].idxmax()]
    print(f"Best performing model: {best_model['Model']} (ROC-AUC: {best_model['ROC-AUC']:.4f})")
    print("\nGenerated files:")
    print("  • model_comparison.png - Performance metrics comparison")
    print("  • roc_curves.png - ROC curves for all models")
    print("  • confusion_matrices.png - Confusion matrices for all models")
    print("  • feature_importance.png - Feature importance rankings")
    print("=" * 70)

if __name__ == "__main__":
    main()
