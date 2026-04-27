import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def load_data():
    df = pd.read_csv('data/telco_churn.csv')
    return df

def clean_data(df):
    df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(subset=['TotalCharges'], inplace=True)
    df.drop_duplicates(inplace=True)
    df.drop(columns=['customerID'], inplace=True)
    return df

def run_eda(df):
    print("="*50)
    print("EDA RESULTS")
    print("="*50)

    # 1. Target distribution
    print("\n1. TARGET DISTRIBUTION:")
    print(df['Churn'].value_counts())
    print(df['Churn'].value_counts(normalize=True).round(2))

    # 2. Numeric features vs Churn
    print("\n2. NUMERIC FEATURES MEAN BY CHURN:")
    for col in ['tenure', 'MonthlyCharges', 'TotalCharges']:
        print(f"\n{col}:")
        print(df.groupby('Churn')[col].mean().round(2))

    # 3. Categorical features vs Churn
    print("\n3. CONTRACT TYPE CHURN RATE:")
    print(pd.crosstab(df['Contract'], df['Churn'],
                      normalize='index').round(2))

    print("\n4. INTERNET SERVICE CHURN RATE:")
    print(pd.crosstab(df['InternetService'], df['Churn'],
                      normalize='index').round(2))

    print("\n5. PAYMENT METHOD CHURN RATE:")
    print(pd.crosstab(df['PaymentMethod'], df['Churn'],
                      normalize='index').round(2))

    # 4. Correlation with target
    df_temp = df.copy()
    df_temp['Churn_num'] = df_temp['Churn'].map({'Yes':1,'No':0})
    print("\n6. CORRELATION WITH CHURN:")
    corr = df_temp.corr(numeric_only=True)['Churn_num'].sort_values()
    print(corr)

    # 5. Plots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Target distribution
    df['Churn'].value_counts().plot(kind='bar', ax=axes[0][0],
                                    color=['steelblue','coral'])
    axes[0][0].set_title('Churn Distribution')
    axes[0][0].set_xlabel('')

    # Tenure by Churn
    df.boxplot(column='tenure', by='Churn', ax=axes[0][1])
    axes[0][1].set_title('Tenure by Churn')

    # MonthlyCharges by Churn
    df.boxplot(column='MonthlyCharges', by='Churn', ax=axes[0][2])
    axes[0][2].set_title('Monthly Charges by Churn')

    # Contract vs Churn
    pd.crosstab(df['Contract'], df['Churn']).plot(
        kind='bar', ax=axes[1][0], color=['steelblue','coral'])
    axes[1][0].set_title('Contract vs Churn')

    # Tenure distribution
    df['tenure'].hist(bins=30, ax=axes[1][1], color='steelblue')
    axes[1][1].set_title('Tenure Distribution')

    # MonthlyCharges distribution
    df['MonthlyCharges'].hist(bins=30, ax=axes[1][2], color='coral')
    axes[1][2].set_title('Monthly Charges Distribution')

    plt.tight_layout()
    plt.savefig('notebooks/eda_plots.png')
    print("\nPlots saved to notebooks/eda_plots.png")

if __name__ == '__main__':
    df = load_data()
    df = clean_data(df)
    run_eda(df)