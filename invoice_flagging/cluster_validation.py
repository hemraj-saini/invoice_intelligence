import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind


def cluster_analysis(df):
        
        if "Cluster" not in df.columns:
                raise ValueError("Column 'Cluster' not found.")

        print("=" * 60)
        print("Cluster Analysis")
        print("=" * 60)

        print(f"\nTotal Clusters : {df['Cluster'].nunique()}")

        print("\nCluster Distribution")
        print(df["Cluster"].value_counts().sort_index())

        print("\nCluster Percentage")
        print(
                round(
                df["Cluster"].value_counts(normalize=True)
                .sort_index() * 100,
                2
        )
        )

        print("\nCluster Summary")
        print(
                df.groupby("Cluster")
                  .mean(numeric_only=True)
                  .round(2)
        )

def Correlation_analysis(df):
        
        plt.figure(figsize=(14,9))
        sns.heatmap(df.iloc[: ,1:].corr(),annot=True)
        plt.show()

def perform_ttest(df, metrics):

        normal = df[df["Cluster"] == 0]
        flagged = df[df["Cluster"] == 1]

        results = []
        significant_features = []
        non_significant_features = []

        for metric in metrics:

                normal_mean = normal[metric].mean()
                flagged_mean = flagged[metric].mean()

                _, p_value = ttest_ind(
                        normal[metric].dropna(),
                        flagged[metric].dropna(),
                        equal_var=False
                )

                if p_value < 0.05:

                        significant_features.append(metric)

                        results.append({
                                "Feature": metric,
                                "Normal Mean": round(normal_mean, 2),
                                "Flagged Mean": round(flagged_mean, 2),
                                "P-Value": round(p_value, 4)
                            })

                else:
                        
                        non_significant_features.append(metric)

        results = pd.DataFrame(results)

        print("=" * 50)
        print("T-Test Analysis")
        print("=" * 50)

        print(f"Significant Features     : {len(significant_features)}")
        print(f"Non Significant Features : {len(non_significant_features)}")

        return results, significant_features, non_significant_features
