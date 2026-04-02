import pandas as pd
from scipy import stats
import os

def run_statistics():
    """Calculates statistical significance of the recall drop."""
    csv_path = 'pipeline_results.csv'
    
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Run '--mode batch' first.")
        return

    print("\n--- Running Statistical Significance Test ---")
    df = pd.read_csv(csv_path)
    
    # Paired t-test between Blurred Recall and RL Recall
    t_stat_rl, p_val_rl = stats.ttest_rel(df['Blur_Recall'], df['RL_Recall'])
    
    # Paired t-test between Blurred Recall and Wiener Recall
    t_stat_w, p_val_w = stats.ttest_rel(df['Blur_Recall'], df['Wiener_Recall'])
    
    print(f"Blur vs RL Recall     -> p-value: {p_val_rl:.4f}")
    print(f"Blur vs Wiener Recall -> p-value: {p_val_w:.4f}")
    
    if p_val_rl > 0.05:
        print("\nConclusion: The drop in RL Recall is NOT statistically significant (p > 0.05).")
        print("A larger batch size is needed to prove this trend mathematically.")
    else:
        print("\nConclusion: The drop in RL Recall IS statistically significant (p < 0.05).")