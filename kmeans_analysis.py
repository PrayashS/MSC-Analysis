# import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')


# 1: load excel file

print("=" * 60)
print("  K-MEANS CLUSTERING ANALYSIS")
print("  MSc Research: User Consent and Data Privacy")
print("  Participants: 82")
print("=" * 60)

df_raw = pd.read_excel("survey_responses.xlsx")

print(f"\n File loaded successfully")
print(f"   Total rows: {len(df_raw)}")
print(f"   Total columns: {len(df_raw.columns)}")
print(f"\n   Columns found:")
for i, col in enumerate(df_raw.columns):
    print(f"   [{i}] {col}")

# 2: remove metadata columns (id,start time, completion time, email, name)

df = df_raw.iloc[:, 6:].copy()

print(f"\n Metadata columns removed")
print(f"   Survey question columns kept: {len(df.columns)}")


# 3: convert all responses to numbers

def convert_to_numeric(df):
    df_numeric = df.copy()
    for col in df_numeric.columns:
        if pd.api.types.is_numeric_dtype(df_numeric[col]):
            continue
        df_numeric[col] = df_numeric[col].astype(str).str.strip()
        df_numeric[col] = df_numeric[col].replace({
            # Yes / No / Unsure
            'Yes': 1, 'No': 0, 'Unsure': 0.5,
            'yes': 1, 'no': 0, 'unsure': 0.5,
            'Maybe': 0.5, 'maybe': 0.5,

            # GDPR awareness
            'Yes fully aware': 2,
            'Partially aware': 1,
            'Not aware at all': 0,

            # GDPR exercise
            'I did not know I could do this': 0,

            # Time reading ToS
            'I never read them': 0,
            'Less than 1 minute': 1,
            '1 to 5 minutes': 2,
            'More than 5 minutes': 3,

            # Social media usage frequency
            'Less than 1 hour': 1,
            '1 to 2 hours': 2,
            '2 to 4 hours': 3,
            'More than 4 hours': 4,

            # Education level
            'Secondary school': 1,
            'Undergraduate degree': 2,
            'Postgraduate degree': 3,
            'Other': 1,

            # Age groups — all MS Forms export formats
            '18 to 24': 1, '18-24': 1, '18 - 24': 1,
            '25 to 34': 2, '25-34': 2, '25 - 34': 2,
            '35 to 44': 3, '35-44': 3, '35 - 44': 3,
            '45 and above': 4, '45+': 4, 'above 45': 4,
            'Above 45': 4, '45 and over': 4, 'Over 45': 4,
        })
        df_numeric[col] = pd.to_numeric(df_numeric[col], errors='coerce')
    return df_numeric

df_numeric = convert_to_numeric(df)

# Fill missing values with median then 0 as safety net
df_numeric = df_numeric.fillna(df_numeric.median(numeric_only=True))
df_numeric = df_numeric.fillna(0)
df_numeric = df_numeric.astype(float)

print(f"\n All responses converted to numeric values")
print(f"   Shape: {df_numeric.shape}")
print(f"   Remaining NaN values: {df_numeric.isnull().sum().sum()}")


# 4: select awareness columns for clustering excluding age and education

awareness_cols = df_numeric.iloc[:, :-2]
print(f"\n Awareness columns selected: {awareness_cols.shape[1]}")


# 5: normalise data

scaler = StandardScaler()
data_scaled = scaler.fit_transform(awareness_cols)
print(f"\n Data normalised successfully")

# 6: Elbow Method - finding optimal number of clusters

print("\n--- Running Elbow Method ---")

inertia = []
silhouette_scores = []
k_range = range(2, 9)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(data_scaled)
    inertia.append(km.inertia_)
    sil = silhouette_score(data_scaled, km.labels_)
    silhouette_scores.append(sil)
    print(f"   K={k} | Inertia: {km.inertia_:.2f} | Silhouette: {sil:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.plot(k_range, inertia, 'bo-', linewidth=2, markersize=8)
ax1.set_xlabel('Number of Clusters (K)', fontsize=12)
ax1.set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
ax1.set_title('Elbow Method — Optimal Number of Clusters', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)

ax2.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
ax2.set_xlabel('Number of Clusters (K)', fontsize=12)
ax2.set_ylabel('Silhouette Score', fontsize=12)
ax2.set_title('Silhouette Score by Number of Clusters', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("chart_elbow_method.png", dpi=150, bbox_inches='tight')
plt.show()
print(" Elbow chart saved: chart_elbow_method.png")

# 7: run K-Means with 3 clusters

OPTIMAL_K = 3

print(f"\n--- Running K-Means with K={OPTIMAL_K} ---")

kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(data_scaled)
df_raw['Cluster'] = cluster_labels
df_numeric['Cluster'] = cluster_labels

print(f" Clustering complete")
cluster_counts = df_raw['Cluster'].value_counts().sort_index()
for cluster, count in cluster_counts.items():
    print(f"   Cluster {cluster}: {count} participants ({count/len(df_raw)*100:.1f}%)")


# 8: label clusters by awareness level

cluster_means = df_numeric.groupby('Cluster').mean()
awareness_mean = cluster_means.iloc[:, :-1].mean(axis=1)
sorted_clusters = awareness_mean.sort_values()
labels = {}
label_names = ['Low Awareness', 'Moderate Awareness', 'High Awareness']
for i, (cluster_id, _) in enumerate(sorted_clusters.items()):
    labels[cluster_id] = label_names[i]

df_raw['Awareness_Level'] = df_raw['Cluster'].map(labels)
df_numeric['Awareness_Level'] = df_numeric['Cluster'].map(labels)

print(f"\n   Cluster Labels:")
for cluster_id, label in labels.items():
    count = (df_raw['Cluster'] == cluster_id).sum()
    print(f"   Cluster {cluster_id} → {label} ({count} participants)")


# 9: CHART 1 — Cluster distribution chart

colours = {
    'High Awareness': '#27ae60',
    'Moderate Awareness': '#f39c12',
    'Low Awareness': '#e74c3c'
}

fig, ax = plt.subplots(figsize=(8, 5))
awareness_counts = df_raw['Awareness_Level'].value_counts()
bars = ax.bar(awareness_counts.index,
              awareness_counts.values,
              color=[colours.get(x, '#999999') for x in awareness_counts.index],
              edgecolor='black', width=0.5)
ax.set_title('User Awareness Clusters\n(K-Means Clustering of 82 Survey Responses)',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Number of Participants', fontsize=12)
ax.set_xlabel('Awareness Level', fontsize=12)
for bar, val in zip(bars, awareness_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val}\n({val/len(df_raw)*100:.1f}%)',
            ha='center', fontsize=11, fontweight='bold')
ax.set_ylim(0, max(awareness_counts.values) + 6)
plt.tight_layout()
plt.savefig("chart1_cluster_distribution.png", dpi=150, bbox_inches='tight')
plt.show()
print(" Chart 1 saved: chart1_cluster_distribution.png")


# 10: CHART 2 — Pca scatter plot


pca = PCA(n_components=2)
pca_result = pca.fit_transform(data_scaled)
df_pca = pd.DataFrame(pca_result, columns=['PC1', 'PC2'])
df_pca['Awareness_Level'] = df_numeric['Awareness_Level'].values

fig, ax = plt.subplots(figsize=(9, 6))
for level, colour in colours.items():
    mask = df_pca['Awareness_Level'] == level
    ax.scatter(df_pca[mask]['PC1'], df_pca[mask]['PC2'],
               c=colour, label=level, s=80, alpha=0.8,
               edgecolors='black', linewidth=0.5)
ax.set_title('K-Means Cluster Visualisation (PCA)\nUser Awareness Groups',
             fontsize=13, fontweight='bold')
ax.set_xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=11)
ax.set_ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=11)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("chart2_cluster_scatter.png", dpi=150, bbox_inches='tight')
plt.show()
print(" Chart 2 saved: chart2_cluster_scatter.png")


# 11: CHART 3 — Cluster profile heatmap

key_questions = awareness_cols.columns[:10].tolist()
heatmap_data = df_numeric.groupby('Awareness_Level')[key_questions].mean()
heatmap_data.columns = [f'Q{i+1}' for i in range(len(key_questions))]

fig, ax = plt.subplots(figsize=(12, 4))
sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='RdYlGn',
            ax=ax, linewidths=0.5, cbar_kws={'label': 'Mean Score'})
ax.set_title('Cluster Profile Heatmap — Mean Scores per Awareness Group',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Survey Questions (Q1–Q10)', fontsize=11)
ax.set_ylabel('Awareness Level', fontsize=11)
plt.tight_layout()
plt.savefig("chart3_cluster_heatmap.png", dpi=150, bbox_inches='tight')
plt.show()
print(" Chart 3 saved: chart3_cluster_heatmap.png")


# 12: CHARTS 4 AND 5 — age and education distribution
# Reads directly from original Excel by column name

# Read age and education directly by column name from original raw data
age_col_name = [col for col in df_raw.columns if 'age' in col.lower()][0]
edu_col_name = [col for col in df_raw.columns if 'education' in col.lower()][0]

print(f"\n Age column found: {age_col_name}")
print(f" Education column found: {edu_col_name}")

df_plot = pd.DataFrame({
    'Awareness_Level': df_raw['Awareness_Level'].values,
    'Age': df_raw[age_col_name].astype(str).str.strip(),
    'Education': df_raw[edu_col_name].astype(str).str.strip()
})

# Chart 4: Age Distribution
fig, ax = plt.subplots(figsize=(10, 5))
age_cluster = df_plot.groupby('Awareness_Level')['Age'].value_counts(normalize=True).unstack().fillna(0) * 100
age_cluster.plot(kind='bar', ax=ax, edgecolor='black', width=0.6)
ax.set_title('Age Group Distribution Across Awareness Clusters',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Percentage of Participants (%)', fontsize=11)
ax.set_xlabel('Awareness Level', fontsize=11)
ax.legend(title='Age Group', bbox_to_anchor=(1.05, 1), loc='upper left')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig("chart4_age_distribution.png", dpi=150, bbox_inches='tight')
plt.show()
print(" Chart 4 saved: chart4_age_distribution.png")

# Chart 5: Education Distribution
fig, ax = plt.subplots(figsize=(10, 5))
edu_cluster = df_plot.groupby('Awareness_Level')['Education'].value_counts(normalize=True).unstack().fillna(0) * 100
edu_cluster.plot(kind='bar', ax=ax, edgecolor='black', width=0.6)
ax.set_title('Education Level Distribution Across Awareness Clusters',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Percentage of Participants (%)', fontsize=11)
ax.set_xlabel('Awareness Level', fontsize=11)
ax.legend(title='Education Level', bbox_to_anchor=(1.05, 1), loc='upper left')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig("chart5_education_distribution.png", dpi=150, bbox_inches='tight')
plt.show()
print(" Chart 5 saved: chart5_education_distribution.png")


# 14: Print findings summary

print("\n")
print("=" * 60)
print("  CLUSTER PROFILES SUMMARY")
print("=" * 60)

for level in ['High Awareness', 'Moderate Awareness', 'Low Awareness']:
    group = df_numeric[df_numeric['Awareness_Level'] == level]
    count = len(group)
    pct = count / len(df_numeric) * 100
    avg = group.iloc[:, :-4].mean().mean()
    print(f"\n{level}")
    print(f"  Participants : {count} ({pct:.1f}%)")
    print(f"  Avg Score   : {avg:.2f}")


# 15: Saving result to excel

df_raw.to_excel("clustering_results.xlsx", index=False)

print("\n")
print("=" * 60)
print("  ANALYSIS COMPLETE")
print(f"  Total participants: {len(df_raw)}")
print(f"  Clusters: {OPTIMAL_K} (High / Moderate / Low Awareness)")
print("  Charts saved as PNG files in your MSc Analysis folder")
print("  Full results saved to: clustering_results.xlsx")
print("=" * 60)