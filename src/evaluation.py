from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve,
    precision_score, recall_score, f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import shap
import joblib


def evaluate_all(results, y_test):
    print("="*50)
    print("MODEL EVALUATION SUMMARY")
    print("="*50)

    summary = []

    for name, res in results.items():
        y_pred = res['y_pred']
        y_prob = res['y_prob']

        precision = precision_score(y_test, y_pred)
        recall    = recall_score(y_test, y_pred)
        f1        = f1_score(y_test, y_pred)
        auc       = roc_auc_score(y_test, y_prob)

        summary.append({
            'Model'    : name,
            'Precision': round(precision, 3),
            'Recall'   : round(recall, 3),
            'F1'       : round(f1, 3),
            'AUC'      : round(auc, 3)
        })

    print(f"\n{'Model':<25} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC':>10}")
    print("-"*65)
    for row in summary:
        print(f"{row['Model']:<25} {row['Precision']:>10} {row['Recall']:>10} {row['F1']:>10} {row['AUC']:>10}")

    best = max(summary, key=lambda x: x['AUC'])
    best_recall = max(summary, key=lambda x: x['Recall'])
    print(f"\nBest model by AUC    : {best['Model']} — AUC {best['AUC']}")
    print(f"Best model by Recall : {best_recall['Model']} — Recall {best_recall['Recall']}")

    return summary


def plot_confusion_matrix(results, y_test, best_name):
    print("\n" + "="*50)
    print(f"CONFUSION MATRIX — {best_name}")
    print("="*50)

    y_pred = results[best_name]['y_pred']
    cm = confusion_matrix(y_test, y_pred)

    print(f"\nTP: {cm[1][1]}  FN: {cm[1][0]}")
    print(f"FP: {cm[0][1]}  TN: {cm[0][0]}")
    print(f"\nTP = Churner caught correctly")
    print(f"FN = Churner missed — most dangerous")
    print(f"FP = False alarm — predicted churn but stayed")
    print(f"TN = Correctly predicted stayed")

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted No', 'Predicted Yes'],
                yticklabels=['Actual No', 'Actual Yes'])
    plt.title(f'Confusion Matrix — {best_name}')
    plt.tight_layout()
    plt.savefig('notebooks/confusion_matrix.png')
    print("\nConfusion matrix saved to notebooks/confusion_matrix.png")


def plot_roc_curves(results, y_test):
    plt.figure(figsize=(8, 6))

    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        auc = res['auc']
        plt.plot(fpr, tpr, label=f"{name} (AUC={round(auc,3)})")

    plt.plot([0,1], [0,1], 'k--', label='Random (AUC=0.5)')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('ROC Curves — All Models')
    plt.legend()
    plt.tight_layout()
    plt.savefig('notebooks/roc_curves.png')
    print("ROC curves saved to notebooks/roc_curves.png")


def run_shap(model, X_test, feature_names):
    print("\n" + "="*50)
    print("SHAP — MODEL EXPLAINABILITY")
    print("="*50)

    # Create SHAP explainer
    explainer  = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    print("\nSHAP values computed successfully")
    print(f"Shape: {shap_values.shape}")

    # Plot 1 — Summary plot (feature importance)
    plt.figure()
    shap.summary_plot(
        shap_values, X_test,
        feature_names=feature_names,
        show=False
    )
    plt.tight_layout()
    plt.savefig('notebooks/shap_summary.png', bbox_inches='tight')
    print("SHAP summary plot saved to notebooks/shap_summary.png")

    # Plot 2 — Bar plot (mean importance)
    plt.figure()
    shap.summary_plot(
        shap_values, X_test,
        feature_names=feature_names,
        plot_type='bar',
        show=False
    )
    plt.tight_layout()
    plt.savefig('notebooks/shap_importance.png', bbox_inches='tight')
    print("SHAP importance plot saved to notebooks/shap_importance.png")

    # Top 5 most important features
    mean_shap = np.abs(shap_values).mean(axis=0)
    top_idx   = mean_shap.argsort()[::-1][:5]

    print("\nTop 5 features by SHAP importance:")
    for i, idx in enumerate(top_idx):
        print(f"  {i+1}. {feature_names[idx]:<30} SHAP: {round(mean_shap[idx], 4)}")

    return shap_values, explainer


if __name__ == '__main__':
    from src.data_loader import load_data, clean_data
    from src.preprocessing import preprocess, apply_smote
    from src.model import train_all_models, tune_best_model
    import pandas as pd

    df = load_data()
    df = clean_data(df)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    results, best_name = train_all_models(
        X_train_sm, y_train_sm, X_test, y_test)

    tuned_model = tune_best_model(
        X_train_sm, y_train_sm, X_test, y_test)

    summary = evaluate_all(results, y_test)
    plot_confusion_matrix(results, y_test, best_name)
    plot_roc_curves(results, y_test)

    # Get feature names
    df_encoded = df.copy()
    df_encoded['Churn'] = df_encoded['Churn'].map({'Yes':1,'No':0})
    df_encoded = pd.get_dummies(df_encoded,
                                columns=['InternetService',
                                         'Contract',
                                         'PaymentMethod'],
                                drop_first=True)
    feature_names = list(df_encoded.drop(columns=['Churn']).columns)

    run_shap(tuned_model, X_test, feature_names)