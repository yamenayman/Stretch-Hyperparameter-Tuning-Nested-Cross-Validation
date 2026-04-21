import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data():
    df = pd.read_csv('data/telecom_churn.csv')
    df = df.drop(columns=['customer_id'])
    
    # Handle missing values if any
    df = df.dropna()
    
    X = df.drop(columns=['churned'])
    y = df['churned']
    
    # Encode categorical variables
    categorical_cols = X.select_dtypes(include=['object']).columns
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    return X, y

def part1_grid_search(X, y):
    print("=== Part 1: GridSearchCV ===")
    rf = RandomForestClassifier(random_state=42, class_weight='balanced')
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 10, 20, None],
        'min_samples_split': [2, 5, 10]
    }
    
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(rf, param_grid, cv=inner_cv, scoring='f1', n_jobs=-1)
    grid.fit(X, y)
    
    print(f"Best parameters: {grid.best_params_}")
    print(f"Best F1 Score: {grid.best_score_:.4f}")
    
    # Extract results for heatmap
    results = pd.DataFrame(grid.cv_results_)
    
    # We will fix min_samples_split at its best value for the heatmap
    best_min_samples = grid.best_params_['min_samples_split']
    filtered_results = results[results['param_min_samples_split'] == best_min_samples]
    
    # Create pivot table for the heatmap
    heatmap_data = filtered_results.pivot(
        index='param_max_depth',
        columns='param_n_estimators',
        values='mean_test_score'
    )
    
    # Handle 'None' if it exists in index by casting to string for plotting
    heatmap_data.index = [str(idx) if pd.notna(idx) else 'None' for idx in heatmap_data.index]
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(heatmap_data, annot=True, fmt=".4f", cmap="YlGnBu", cbar_kws={'label': 'F1 Score'})
    plt.title(f"GridSearchCV Results (F1 Score)\nFixed min_samples_split={best_min_samples}")
    plt.ylabel("max_depth")
    plt.xlabel("n_estimators")
    
    plt.tight_layout()
    plt.savefig('heatmap.png', dpi=300)
    plt.close()
    
    print("Heatmap saved to heatmap.png\n")
    return param_grid, inner_cv

def nested_cv(model, param_grid, inner_cv, X, y):
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    
    inner_scores = []
    outer_scores = []
    
    for train_idx, test_idx in outer_cv.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Inner CV to tune hyperparameters
        grid = GridSearchCV(model, param_grid, cv=inner_cv, scoring='f1', n_jobs=-1)
        grid.fit(X_train, y_train)
        
        # Record inner best score
        inner_scores.append(grid.best_score_)
        
        # Evaluate on outer test fold
        best_model = grid.best_estimator_
        preds = best_model.predict(X_test)
        outer_scores.append(f1_score(y_test, preds))
        
    return np.mean(inner_scores), np.mean(outer_scores)

def part2_nested_cv(X, y, rf_param_grid, inner_cv):
    print("=== Part 2: Nested Cross-Validation ===")
    
    # Random Forest
    rf = RandomForestClassifier(random_state=42, class_weight='balanced')
    rf_inner_mean, rf_outer_mean = nested_cv(rf, rf_param_grid, inner_cv, X, y)
    
    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42, class_weight='balanced')
    dt_param_grid = {
        'max_depth': [3, 5, 10, 20, None],
        'min_samples_split': [2, 5, 10]
    }
    dt_inner_mean, dt_outer_mean = nested_cv(dt, dt_param_grid, inner_cv, X, y)
    
    print(f"Random Forest - Inner CV Score: {rf_inner_mean:.4f}, Outer CV Score: {rf_outer_mean:.4f}, Gap: {rf_inner_mean - rf_outer_mean:.4f}")
    print(f"Decision Tree - Inner CV Score:  {dt_inner_mean:.4f}, Outer CV Score: {dt_outer_mean:.4f}, Gap: {dt_inner_mean - dt_outer_mean:.4f}")
    
    results = pd.DataFrame({
        "Metric": ["Inner best_score_ (mean across 5 outer folds)", "Outer nested CV score (mean across 5 outer folds)", "Gap (inner - outer)"],
        "Random Forest": [f"{rf_inner_mean:.4f}", f"{rf_outer_mean:.4f}", f"{(rf_inner_mean - rf_outer_mean):.4f}"],
        "Decision Tree": [f"{dt_inner_mean:.4f}", f"{dt_outer_mean:.4f}", f"{(dt_inner_mean - dt_outer_mean):.4f}"]
    })
    
    md_table = "| Metric | Random Forest | Decision Tree |\n| --- | --- | --- |\n"
    for i, row in results.iterrows():
        md_table += f"| {row['Metric']} | {row['Random Forest']} | {row['Decision Tree']} |\n"
    
    print("\nComparison Table:")
    print(md_table)
    
    with open('nested_cv_results.md', 'w') as f:
        f.write("# Nested CV Comparison Table\n\n")
        f.write(md_table)
    print("\nNested CV results saved to nested_cv_results.md")

if __name__ == "__main__":
    X, y = load_and_preprocess_data()
    # Explicitly reset index to ensure .iloc works properly
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    
    rf_param_grid, inner_cv = part1_grid_search(X, y)
    part2_nested_cv(X, y, rf_param_grid, inner_cv)
