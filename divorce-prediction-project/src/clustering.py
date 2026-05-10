from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA

from preprocessing import CLUSTER_FEATURES, FIGURES_DIR, PROCESSED_DATA_PATH, PROJECT_ROOT, load_data, prepare_clustering_data


REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


def plot_elbow(x_scaled: pd.DataFrame, output_path: str | Path, max_k: int = 10) -> list[float]:
    """Save the K-Means elbow chart."""
    inertia = []
    k_range = range(1, max_k + 1)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(x_scaled)
        inertia.append(kmeans.inertia_)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(k_range, inertia, marker="o", linestyle="-", color="#2ca02c", linewidth=2)
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Distortion")
    plt.title("Elbow Method for K-Means")
    plt.xticks(list(k_range))
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return inertia


def run_kmeans(df: pd.DataFrame, n_clusters: int = 3):
    """Fit K-Means on the selected scaled features and return labels/profile."""
    x_scaled, scaler = prepare_clustering_data(df)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(x_scaled)

    clustered = df.copy()
    clustered["Cluster"] = labels
    profile = clustered.groupby("Cluster")[CLUSTER_FEATURES].mean().round(2)
    return clustered, profile, kmeans, scaler, x_scaled


def plot_pca_clusters(x_scaled: pd.DataFrame, labels, output_path: str | Path) -> None:
    """Save a 2D PCA scatter plot for cluster visualization."""
    x_pca = PCA(n_components=2).fit_transform(x_scaled)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=x_pca[:, 0], y=x_pca[:, 1], hue=labels, palette="viridis", s=70, alpha=0.7)
    plt.title("PCA Cluster Map (K=3)", fontsize=14, fontweight="bold")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Cluster")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_hierarchical(df: pd.DataFrame, n_clusters: int = 3) -> pd.DataFrame:
    """Fit hierarchical clustering on the same scaled feature set."""
    x_scaled, _ = prepare_clustering_data(df)
    hc = AgglomerativeClustering(n_clusters=n_clusters, metric="euclidean", linkage="ward")
    labels = hc.fit_predict(x_scaled)

    result = df[CLUSTER_FEATURES].copy()
    result["hc_cluster"] = labels
    return result.groupby("hc_cluster").mean().round(2)


def main() -> None:
    df = load_data(PROCESSED_DATA_PATH)
    clustered, profile, _, _, x_scaled = run_kmeans(df, n_clusters=3)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    profile.to_csv(REPORTS_DIR / "kmeans_cluster_profile.csv")
    run_hierarchical(df).to_csv(REPORTS_DIR / "hierarchical_cluster_profile.csv")
    clustered.to_csv(REPORTS_DIR / "clustered_divorce_data.csv", index=False)

    plot_elbow(x_scaled, FIGURES_DIR / "kmeans_elbow.png")
    plot_pca_clusters(x_scaled, clustered["Cluster"], FIGURES_DIR / "pca_clusters.png")

    print(profile)
    print(f"Saved PCA cluster chart: {FIGURES_DIR / 'pca_clusters.png'}")


if __name__ == "__main__":
    main()

