from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import joblib

def find_best_cluster(X, min_clusters=2, max_clusters=10):

        inertia = []
        silhouette_scores = []

        print("=" * 50)
        print("Cluster Evaluation")
        print("=" * 50)

        for k in range(min_clusters, max_clusters + 1):

                model = KMeans(
                n_clusters=k,
                random_state=42,
                n_init="auto"
                )

                labels = model.fit_predict(X)

                score = silhouette_score(X, labels)

                inertia.append(model.inertia_)
                silhouette_scores.append(score)

                print(
                        f"k={k} | "
                        f"Inertia={model.inertia_:.2f} | "
                        f"Silhouette={score:.4f}"
                )

        best_k = silhouette_scores.index(max(silhouette_scores)) + min_clusters

        print(f"\nBest Cluster: {best_k}")

        return {
                "best_k": best_k,
                "inertia": inertia,
                "silhouette_scores": silhouette_scores
            }


def plot_elbow(inertia, min_clusters=2):

        k_range = range(
                min_clusters,
                min_clusters + len(inertia["inertia"])
        )

        plt.figure(figsize=(6, 4))
        plt.plot(k_range, inertia["inertia"], marker="o")
        plt.xlabel("Number of Clusters (k)")
        plt.ylabel("Inertia")
        plt.title("Elbow Method")
        plt.grid(True)
        plt.show()

def plot_silhouette(silhouette_scores, min_clusters=2):

        k_range = range(
        min_clusters,
        min_clusters + len(silhouette_scores["silhouette_scores"])
        )

        plt.figure(figsize=(6, 4))
        plt.plot(k_range, silhouette_scores["silhouette_scores"], marker="o")
        plt.xlabel("Number of Clusters (k)")
        plt.ylabel("Silhouette Score")
        plt.title("Silhouette Score")
        plt.grid(True)
        plt.show()

def train_cluster_model(X,n_cluster):
        
        kmean=KMeans(n_clusters=n_cluster,random_state=42,n_init=10)
        cluster_labels = kmean.fit_predict(X)

        # Save model
        joblib.dump(kmean, "models/cluster_model.pkl")

        return cluster_labels

def add_cluster(df, cluster):

        df = df.copy()

        df["Cluster"] = cluster

        return df
