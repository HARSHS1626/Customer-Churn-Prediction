from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, roc_auc_score,
                              recall_score, f1_score)
from sklearn.model_selection import GridSearchCV
import joblib
import os


def train_all_models(X_train, y_train, X_test, y_test):
    print("="*50)
    print("TRAINING 4 MODELS")
    print("="*50)

    models = {
        'Logistic Regression': LogisticRegression(
            random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(
            random_state=42),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(
            n_estimators=100, random_state=42,
            eval_metric='logloss', verbosity=0)
    }

    results = {}

    for name, model in models.items():
        print(f"\n--- {name} ---")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        print(classification_report(y_test, y_pred))
        print(f"ROC-AUC: {round(auc, 4)}")
        results[name] = {
            'model': model,
            'auc'  : auc,
            'y_pred': y_pred,
            'y_prob': y_prob
        }

    best_name = max(results, key=lambda x: results[x]['auc'])
    print("\n" + "="*50)
    print(f"BEST MODEL: {best_name}")
    print(f"AUC: {round(results[best_name]['auc'], 4)}")
    print("="*50)

    os.makedirs('models', exist_ok=True)
    joblib.dump(results[best_name]['model'], 'models/model.pkl')
    print(f"Best model saved to models/model.pkl")

    return results, best_name


def tune_best_model(X_train, y_train, X_test, y_test):
    print("="*50)
    print("HYPERPARAMETER TUNING — XGBoost")
    print("="*50)

    param_grid = {
        'n_estimators'    : [100, 200],
        'max_depth'       : [3, 5, 7],
        'learning_rate'   : [0.01, 0.1],
        'subsample'       : [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }

    xgb = XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )

    grid = GridSearchCV(
        xgb,
        param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )

    print("\nRunning GridSearchCV — this takes 2-3 minutes...")
    grid.fit(X_train, y_train)

    print(f"\nBest params: {grid.best_params_}")
    print(f"Best CV AUC: {round(grid.best_score_, 4)}")

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    auc    = roc_auc_score(y_test, y_prob)
    recall = recall_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred)

    print(f"\nTuned XGBoost on test set:")
    print(f"AUC    : {round(auc, 4)}")
    print(f"Recall : {round(recall, 4)}")
    print(f"F1     : {round(f1, 4)}")
    print(classification_report(y_test, y_pred))

    joblib.dump(best_model, 'models/model.pkl')
    print("Tuned model saved to models/model.pkl")

    return best_model


if __name__ == '__main__':
    from src.data_loader import load_data, clean_data
    from src.preprocessing import preprocess, apply_smote

    df = load_data()
    df = clean_data(df)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    X_train_sm, y_train_sm = apply_smote(X_train, y_train)

    results, best = train_all_models(
        X_train_sm, y_train_sm, X_test, y_test)

    tuned_model = tune_best_model(
        X_train_sm, y_train_sm, X_test, y_test)