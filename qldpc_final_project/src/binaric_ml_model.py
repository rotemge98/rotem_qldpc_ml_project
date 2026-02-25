from typing import Counter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

def final_analysis_run():
    # 1. Load Data
    df = pd.read_csv("/Users/rotem.gefen/Documents/uni studies/מחשוב קוונטי/qldpc_final_project/data/qldpc_dataset_HGP02try.csv") 
    df = df.fillna(0)
    df = df.replace([np.inf, -np.inf], 0)

    # 2. Define "Elite" (Top 20%)
    quantile_cutoff = df['logical_error_rate'].quantile(0.20)
    df['is_elite'] = (df['logical_error_rate'] <= quantile_cutoff).astype(int)
    # Calculate Top 10% Threshold for later analysis (The "Super Elite")
    quantile_cutoff_10 = df['logical_error_rate'].quantile(0.10)
    df['is_top_10'] = (df['logical_error_rate'] <= quantile_cutoff_10).astype(int)

    # 3. Avg elite LER
    sum1=0
    counter=0
    for ler,elite in zip(df['logical_error_rate'],df['is_elite']):
        if elite:
            sum1+=ler
            counter+=1
    print("Avg elite LER:", sum1/counter)

    # 4. Features (Optimized List)
    # We KEEP Rate (as control) and DROP Girth (bad data)
    df['rate'] = df['k_logical'] / df['n_qubits']
    df['density_cycles'] = df['seed_density'] * df['seed_4cycles']
    
    features = ['n_qubits', 'k_logical', 'seed_density', 'seed_4cycles', 'seed_spectral', 'seed_spectral_gap', 'rate', 'density_cycles']
    
    X = df[features]
    y = df['is_elite']

    # 5. Split
    # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_test, y_train, y_test, _, y_test_super = train_test_split(
        X, y, df['is_top_10'], test_size=0.2, random_state=42)

    # 6. Train XGBoost
    # Weighted training to find the minority "Elite" class
    ratio = (len(y) - sum(y)) / sum(y)
    model = xgb.XGBClassifier(
        n_estimators=500, 
        learning_rate=0.05, 
        max_depth=6, 
        scale_pos_weight=ratio, 
        use_label_encoder=False, 
        eval_metric='logloss'
    )
    
    print("Training Final Model...")
    model.fit(X_train, y_train)

    # 7. Evaluate
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("\n" + "="*40)
    print(f"FINAL ACCURACY: {acc:.2%}")
    print("="*40)
    
    # The detailed report you wanted
    print("\n--- Detailed Classification Report ---")
    print(classification_report(y_test, preds, target_names=['Standard', 'Elite']))

    # --- NEW SECTION: "Super Elite" Sensitivity ---
    print("\n" + "="*40)
    print("SENSITIVITY ANALYSIS: DOES IT FIND THE BEST OF THE BEST?")
    print("="*40)
    
    # Filter the test set to look ONLY at the Top 10% codes
    super_elite_indices = y_test_super == 1
    total_super_elites = sum(super_elite_indices)
    
    # How many of these 'Top 10%' did our model predict as 'Elite' (1)?
    caught_super_elites = sum(preds[super_elite_indices] == 1)
    
    recall_top_10 = caught_super_elites / total_super_elites if total_super_elites > 0 else 0
    
    print(f"Total 'Top 10%' Codes in Test Set: {total_super_elites}")
    print(f"Model Identified as Elite:          {caught_super_elites}")
    print(f"Recall on Top 10% (The 'Gold'):     {recall_top_10:.2%}")

    # 8. Visualization Panel
    plt.figure(figsize=(12, 5))

    # Plot A: Confusion Matrix (Where did we make mistakes?)
    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Predicted Standard', 'Predicted Elite'], 
                yticklabels=['Actual Standard', 'Actual Elite'])
    plt.title(f"Confusion Matrix (Acc: {acc:.1%})")
    plt.ylabel('Actual')
    plt.xlabel('Predicted')

    # Plot B: Feature Importance (The Physics)
    plt.subplot(1, 2, 2)
    xgb.plot_importance(model, importance_type='weight', ax=plt.gca(), 
                        title='What Drives Performance?', show_values=False, height=0.5)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    final_analysis_run()