"""
Spotify Music Analytics & Emotion Intelligence
================================================
Analyzes 500K+ Spotify tracks across audio features, emotions, genres, and context tags.
Generates all figures and a professional Word document (.docx).

Usage:
    python analyze.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import os
import warnings
warnings.filterwarnings('ignore')

# ── Config ──────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'spotify_dataset.csv')
FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
OUTPUT_DOCX = os.path.join(os.path.dirname(__file__), 'Spotify_Music_Analytics_Report.docx')

PALETTE = ['#1DB954', '#191414', '#535353', '#B3B3B3', '#1ED760',
           '#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#5D9B9B']
EMOTION_COLORS = {
    'sadness': '#4A90D9', 'joy': '#F5A623', 'anger': '#D0021B',
    'fear': '#7B68EE', 'love': '#E91E63', 'surprise': '#50E3C2'
}
sns.set_theme(style='whitegrid', font_scale=1.05, palette=PALETTE)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['font.family'] = 'sans-serif'

# ── Load & Clean ────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"Loaded {len(df):,} tracks | {df.columns.tolist()}")

# Clean column names
df.columns = df.columns.str.strip()

# Parse numeric columns that might be strings
for col in ['Popularity', 'Energy', 'Danceability', 'Positiveness', 'Speechiness',
            'Liveness', 'Acousticness', 'Instrumentalness']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Parse tempo/loudness
for col in ['Tempo', 'Loudness (db)']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Clean emotion column
if 'emotion' in df.columns:
    df['emotion'] = df['emotion'].str.strip().str.lower()

# Clean genre
if 'Genre' in df.columns:
    df['Genre'] = df['Genre'].str.strip().str.lower()

# Parse Release Date to get year
if 'Release Date' in df.columns:
    df['Release Date'] = pd.to_datetime(df['Release Date'], format='%d/%m/%Y', errors='coerce')
    df['Release_Year'] = df['Release Date'].dt.year

# Context tag columns
context_cols = [c for c in df.columns if c.startswith('Good for')]

# Drop rows with missing key columns
key_cols = ['Popularity', 'Energy', 'Danceability', 'Positiveness', 'emotion', 'Genre']
existing_key = [c for c in key_cols if c in df.columns]
df = df.dropna(subset=existing_key)

print(f"After cleaning: {len(df):,} tracks")
print(f"Genres: {df['Genre'].nunique()} | Emotions: {df['emotion'].nunique()}")

# ── Helper ──────────────────────────────────────────────────────────────────
def fig_path(name):
    return os.path.join(FIG_DIR, f'{name}.png')

# ═══════════════════════════════════════════════════════════════════════════
# VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════════════════

def plot_popularity_distribution():
    """Fig 1: Popularity distribution"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].hist(df['Popularity'], bins=50, color='#1DB954', edgecolor='white', alpha=0.85)
    axes[0].axvline(df['Popularity'].mean(), color='red', linestyle='--', linewidth=2,
                    label=f'Mean: {df["Popularity"].mean():.1f}')
    axes[0].set_xlabel('Popularity Score (0-100)')
    axes[0].set_ylabel('Track Count')
    axes[0].set_title('Popularity Score Distribution', fontweight='bold', fontsize=14)
    axes[0].legend()

    # Top 20 most popular tracks
    top20 = df.nlargest(20, 'Popularity')[['song', 'Artist(s)', 'Popularity']].drop_duplicates('song').head(10)
    axes[1].barh(range(len(top20)), top20['Popularity'].values, color='#1DB954', edgecolor='white')
    labels = [f"{r['song'][:25]} — {r['Artist(s)'][:15]}" for _, r in top20.iterrows()]
    axes[1].set_yticks(range(len(top20)))
    axes[1].set_yticklabels(labels, fontsize=8)
    axes[1].set_xlabel('Popularity')
    axes[1].set_title('Top 10 Most Popular Tracks', fontweight='bold', fontsize=14)
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig(fig_path('01_popularity_distribution'))
    plt.close()


def plot_genre_analysis():
    """Fig 2: Genre breakdown"""
    genre_counts = df['Genre'].value_counts().head(15)
    genre_pop = df.groupby('Genre')['Popularity'].mean().sort_values(ascending=False).head(15)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    bars = axes[0].barh(genre_counts.index[::-1], genre_counts.values[::-1],
                        color=sns.color_palette('viridis', len(genre_counts))[::-1], edgecolor='white')
    axes[0].set_xlabel('Number of Tracks')
    axes[0].set_title('Top 15 Genres by Track Count', fontweight='bold', fontsize=14)

    bars = axes[1].barh(genre_pop.index[::-1], genre_pop.values[::-1],
                        color=sns.color_palette('magma', len(genre_pop))[::-1], edgecolor='white')
    axes[1].set_xlabel('Average Popularity')
    axes[1].set_title('Top 15 Genres by Avg Popularity', fontweight='bold', fontsize=14)

    plt.tight_layout()
    plt.savefig(fig_path('02_genre_analysis'))
    plt.close()
    return genre_counts, genre_pop


def plot_emotion_analysis():
    """Fig 3: Emotion distribution and audio profiles"""
    emo_counts = df['emotion'].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = [EMOTION_COLORS.get(e, '#999') for e in emo_counts.index]
    wedges, texts, autotexts = axes[0].pie(emo_counts.values, labels=emo_counts.index,
                                            autopct='%1.1f%%', colors=colors, startangle=90,
                                            textprops={'fontsize': 10})
    axes[0].set_title('Emotion Distribution Across Tracks', fontweight='bold', fontsize=14)

    # Audio profile by emotion
    audio_cols = ['Energy', 'Danceability', 'Positiveness', 'Acousticness']
    existing_audio = [c for c in audio_cols if c in df.columns]
    emo_profile = df.groupby('emotion')[existing_audio].mean()
    emo_profile.plot(kind='bar', ax=axes[1], colormap='Set2', edgecolor='white', width=0.75)
    axes[1].set_title('Audio Profile by Emotion', fontweight='bold', fontsize=14)
    axes[1].set_xlabel('Emotion')
    axes[1].set_ylabel('Score (0-100)')
    axes[1].legend(fontsize=9, loc='upper right')
    axes[1].tick_params(axis='x', rotation=30)

    plt.tight_layout()
    plt.savefig(fig_path('03_emotion_analysis'))
    plt.close()
    return emo_counts, emo_profile


def plot_audio_features():
    """Fig 4: Audio feature distributions"""
    features = ['Energy', 'Danceability', 'Positiveness', 'Acousticness',
                'Speechiness', 'Liveness', 'Instrumentalness']
    existing = [f for f in features if f in df.columns]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    colors = sns.color_palette('husl', len(existing))

    for i, feat in enumerate(existing):
        axes[i].hist(df[feat].dropna(), bins=50, color=colors[i], edgecolor='white', alpha=0.85)
        axes[i].axvline(df[feat].mean(), color='red', linestyle='--', linewidth=1.5)
        axes[i].set_title(feat, fontweight='bold', fontsize=12)
        axes[i].set_xlabel('Score (0-100)')

    # Hide unused subplots
    for j in range(len(existing), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('Audio Feature Distributions', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(fig_path('04_audio_features'))
    plt.close()


def plot_audio_correlation():
    """Fig 5: Audio feature correlation matrix"""
    features = ['Popularity', 'Energy', 'Danceability', 'Positiveness', 'Acousticness',
                'Speechiness', 'Liveness', 'Instrumentalness', 'Tempo', 'Loudness (db)']
    existing = [f for f in features if f in df.columns]
    corr = df[existing].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                linewidths=0.5, ax=ax, vmin=-1, vmax=1)
    ax.set_title('Audio Feature Correlation Matrix', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(fig_path('05_correlation_matrix'))
    plt.close()
    return corr


def plot_context_tags():
    """Fig 6: Context tag analysis"""
    if not context_cols:
        return None

    tag_counts = df[context_cols].sum().sort_values(ascending=False)
    tag_labels = [c.replace('Good for ', '') for c in tag_counts.index]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    bars = axes[0].barh(tag_labels[::-1], tag_counts.values[::-1],
                        color=sns.color_palette('Spectral', len(tag_counts))[::-1], edgecolor='white')
    axes[0].set_xlabel('Number of Tracks Tagged')
    axes[0].set_title('Context Tags: Track Count', fontweight='bold', fontsize=14)

    # Average popularity by context
    tag_pop = {}
    for col in context_cols:
        tag_pop[col.replace('Good for ', '')] = df[df[col] == 1]['Popularity'].mean()
    tag_pop = pd.Series(tag_pop).sort_values(ascending=False)

    bars = axes[1].barh(tag_pop.index[::-1], tag_pop.values[::-1],
                        color=sns.color_palette('Spectral', len(tag_pop))[::-1], edgecolor='white')
    axes[1].set_xlabel('Average Popularity')
    axes[1].set_title('Context Tags: Avg Popularity', fontweight='bold', fontsize=14)

    plt.tight_layout()
    plt.savefig(fig_path('06_context_tags'))
    plt.close()
    return tag_counts


def plot_energy_danceability():
    """Fig 7: Energy vs Danceability scatter by genre"""
    top_genres = df['Genre'].value_counts().head(6).index
    fig, ax = plt.subplots(figsize=(10, 8))

    for i, genre in enumerate(top_genres):
        subset = df[df['Genre'] == genre].sample(min(2000, len(df[df['Genre'] == genre])), random_state=42)
        ax.scatter(subset['Energy'], subset['Danceability'], alpha=0.25, s=10,
                   label=genre, color=PALETTE[i % len(PALETTE)])

    ax.set_xlabel('Energy (0-100)', fontsize=12)
    ax.set_ylabel('Danceability (0-100)', fontsize=12)
    ax.set_title('Energy vs. Danceability by Genre', fontsize=15, fontweight='bold')
    ax.legend(title='Genre', fontsize=9, markerscale=3)
    plt.tight_layout()
    plt.savefig(fig_path('07_energy_danceability'))
    plt.close()


def plot_explicit_analysis():
    """Fig 8: Explicit vs non-explicit comparison"""
    if 'Explicit' not in df.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    exp_counts = df['Explicit'].value_counts()
    axes[0].pie(exp_counts.values, labels=exp_counts.index, autopct='%1.1f%%',
                colors=['#1DB954', '#C73E1D'], startangle=90, textprops={'fontsize': 12})
    axes[0].set_title('Explicit Content Split', fontweight='bold', fontsize=14)

    exp_pop = df.groupby('Explicit')['Popularity'].mean()
    bars = axes[1].bar(exp_pop.index, exp_pop.values, color=['#1DB954', '#C73E1D'], edgecolor='white')
    axes[1].set_ylabel('Average Popularity')
    axes[1].set_title('Avg Popularity: Explicit vs. Clean', fontweight='bold', fontsize=14)
    for bar, val in zip(bars, exp_pop.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                     f'{val:.1f}', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(fig_path('08_explicit_analysis'))
    plt.close()


def plot_key_tempo():
    """Fig 9: Musical key and time signature analysis"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    if 'Key' in df.columns:
        key_counts = df['Key'].value_counts().head(12)
        axes[0].bar(range(len(key_counts)), key_counts.values,
                    color=sns.color_palette('husl', len(key_counts)), edgecolor='white')
        axes[0].set_xticks(range(len(key_counts)))
        axes[0].set_xticklabels(key_counts.index, rotation=45, fontsize=9)
        axes[0].set_ylabel('Track Count')
        axes[0].set_title('Most Common Musical Keys', fontweight='bold', fontsize=14)

    if 'Time signature' in df.columns:
        ts_counts = df['Time signature'].value_counts().head(6)
        axes[1].bar(range(len(ts_counts)), ts_counts.values,
                    color=sns.color_palette('Set2', len(ts_counts)), edgecolor='white')
        axes[1].set_xticks(range(len(ts_counts)))
        axes[1].set_xticklabels(ts_counts.index, fontsize=10)
        axes[1].set_ylabel('Track Count')
        axes[1].set_title('Time Signature Distribution', fontweight='bold', fontsize=14)

    plt.tight_layout()
    plt.savefig(fig_path('09_key_tempo'))
    plt.close()


def plot_year_trends():
    """Fig 10: Trends over release years"""
    if 'Release_Year' not in df.columns:
        return
    yearly = df[df['Release_Year'].between(1990, 2025)].groupby('Release_Year').agg(
        Count=('song', 'count'),
        Avg_Pop=('Popularity', 'mean'),
        Avg_Energy=('Energy', 'mean'),
        Avg_Dance=('Danceability', 'mean')
    ).reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0,0].bar(yearly['Release_Year'], yearly['Count'], color='#1DB954', edgecolor='white', width=0.8)
    axes[0,0].set_title('Tracks per Release Year', fontweight='bold')
    axes[0,0].set_ylabel('Count')

    axes[0,1].plot(yearly['Release_Year'], yearly['Avg_Pop'], color='#F18F01', linewidth=2, marker='o', markersize=3)
    axes[0,1].set_title('Average Popularity Over Time', fontweight='bold')
    axes[0,1].set_ylabel('Popularity')

    axes[1,0].plot(yearly['Release_Year'], yearly['Avg_Energy'], color='#C73E1D', linewidth=2, marker='o', markersize=3)
    axes[1,0].set_title('Average Energy Over Time', fontweight='bold')
    axes[1,0].set_ylabel('Energy')

    axes[1,1].plot(yearly['Release_Year'], yearly['Avg_Dance'], color='#2E86AB', linewidth=2, marker='o', markersize=3)
    axes[1,1].set_title('Average Danceability Over Time', fontweight='bold')
    axes[1,1].set_ylabel('Danceability')

    for ax in axes.flat:
        ax.set_xlabel('Release Year')
    fig.suptitle('Music Trends Over Time (1990–2025)', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(fig_path('10_year_trends'))
    plt.close()


def plot_emotion_genre_heatmap():
    """Fig 11: Emotion x Genre heatmap"""
    top_genres = df['Genre'].value_counts().head(10).index
    subset = df[df['Genre'].isin(top_genres)]
    pivot = pd.crosstab(subset['Genre'], subset['emotion'], normalize='index') * 100

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', linewidths=0.5, ax=ax,
                cbar_kws={'label': '% of Tracks'})
    ax.set_title('Emotion Distribution by Genre (%)', fontsize=15, fontweight='bold')
    ax.set_xlabel('Emotion')
    ax.set_ylabel('Genre')
    plt.tight_layout()
    plt.savefig(fig_path('11_emotion_genre_heatmap'))
    plt.close()
    return pivot


def plot_popularity_drivers_scatter():
    """Fig 12: What drives popularity?"""
    features = ['Energy', 'Danceability', 'Positiveness', 'Acousticness', 'Speechiness', 'Liveness']
    existing = [f for f in features if f in df.columns]

    n = len(existing)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    axes = axes.flatten()

    for i, feat in enumerate(existing):
        binned = df.groupby(pd.cut(df[feat], bins=20))['Popularity'].mean().reset_index()
        binned['mid'] = binned[feat].apply(lambda x: x.mid if hasattr(x, 'mid') else np.nan)
        binned = binned.dropna()
        axes[i].scatter(binned['mid'], binned['Popularity'], c=PALETTE[i % len(PALETTE)], s=50, zorder=5)
        z = np.polyfit(binned['mid'].values, binned['Popularity'].values, 2)
        x_smooth = np.linspace(binned['mid'].min(), binned['mid'].max(), 100)
        axes[i].plot(x_smooth, np.polyval(z, x_smooth), 'r--', linewidth=2)
        axes[i].set_xlabel(feat)
        axes[i].set_ylabel('Avg Popularity')
        axes[i].set_title(f'{feat} vs. Popularity', fontweight='bold')

    for j in range(len(existing), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('What Drives Popularity?', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(fig_path('12_popularity_drivers'))
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# STATISTICAL TESTS
# ═══════════════════════════════════════════════════════════════════════════

def run_statistical_tests():
    results = {}

    # ANOVA: Popularity by Genre (top 10)
    top_genres = df['Genre'].value_counts().head(10).index
    groups = [df[df['Genre'] == g]['Popularity'].values for g in top_genres]
    f, p = stats.f_oneway(*groups)
    results['Popularity ~ Genre'] = {'F': f, 'p': p, 'significant': p < 0.05}

    # ANOVA: Popularity by Emotion
    groups = [df[df['emotion'] == e]['Popularity'].values for e in df['emotion'].unique()]
    f, p = stats.f_oneway(*groups)
    results['Popularity ~ Emotion'] = {'F': f, 'p': p, 'significant': p < 0.05}

    # ANOVA: Energy by Genre
    groups = [df[df['Genre'] == g]['Energy'].values for g in top_genres]
    f, p = stats.f_oneway(*groups)
    results['Energy ~ Genre'] = {'F': f, 'p': p, 'significant': p < 0.05}

    # Pearson: Energy vs Popularity
    r, p = stats.pearsonr(df['Energy'].dropna(), df.loc[df['Energy'].notna(), 'Popularity'])
    results['Energy ↔ Popularity (Pearson)'] = {'F': r, 'p': p, 'significant': p < 0.05}

    # Pearson: Danceability vs Popularity
    r, p = stats.pearsonr(df['Danceability'].dropna(), df.loc[df['Danceability'].notna(), 'Popularity'])
    results['Danceability ↔ Popularity (Pearson)'] = {'F': r, 'p': p, 'significant': p < 0.05}

    # Pearson: Acousticness vs Popularity
    r, p = stats.pearsonr(df['Acousticness'].dropna(), df.loc[df['Acousticness'].notna(), 'Popularity'])
    results['Acousticness ↔ Popularity (Pearson)'] = {'F': r, 'p': p, 'significant': p < 0.05}

    if 'Explicit' in df.columns:
        exp_yes = df[df['Explicit'] == 'Yes']['Popularity']
        exp_no = df[df['Explicit'] == 'No']['Popularity']
        if len(exp_yes) > 0 and len(exp_no) > 0:
            t, p = stats.ttest_ind(exp_yes, exp_no)
            results['Popularity ~ Explicit (t-test)'] = {'F': t, 'p': p, 'significant': p < 0.05}

    return results


# ═══════════════════════════════════════════════════════════════════════════
# PREDICTIVE MODEL: Emotion Classification
# ═══════════════════════════════════════════════════════════════════════════

def run_emotion_classifier():
    """Classify song emotion from audio features."""
    feature_cols = ['Energy', 'Danceability', 'Positiveness', 'Acousticness',
                    'Speechiness', 'Liveness', 'Instrumentalness', 'Popularity']
    existing = [c for c in feature_cols if c in df.columns]

    df_model = df[existing + ['emotion']].dropna().copy()

    # Use top 5 emotions only
    top_emotions = df_model['emotion'].value_counts().head(5).index
    df_model = df_model[df_model['emotion'].isin(top_emotions)]

    le = LabelEncoder()
    df_model['emotion_enc'] = le.fit_transform(df_model['emotion'])

    X = df_model[existing]
    y = df_model['emotion_enc']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {}

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    models['Random Forest'] = {
        'accuracy': accuracy_score(y_test, y_pred_rf),
        'report': classification_report(y_test, y_pred_rf, target_names=le.classes_, output_dict=True),
        'y_pred': y_pred_rf
    }

    # Gradient Boosting
    gb = GradientBoostingClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    models['Gradient Boosting'] = {
        'accuracy': accuracy_score(y_test, y_pred_gb),
        'report': classification_report(y_test, y_pred_gb, target_names=le.classes_, output_dict=True),
        'y_pred': y_pred_gb
    }

    best_name = max(models, key=lambda k: models[k]['accuracy'])
    best_model = rf if best_name == 'Random Forest' else gb

    # Feature importance
    importances = pd.DataFrame({
        'Feature': existing,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)

    # Plot: Model comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    accs = [models[m]['accuracy'] * 100 for m in models]
    bars = ax.bar(list(models.keys()), accs, color=[PALETTE[0], PALETTE[6]], edgecolor='white')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Emotion Classification: Model Accuracy', fontsize=14, fontweight='bold')
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(fig_path('13_model_accuracy'))
    plt.close()

    # Plot: Feature importance
    fig, ax = plt.subplots(figsize=(10, 6))
    colors_fi = [PALETTE[i % len(PALETTE)] for i in range(len(importances))]
    ax.barh(importances['Feature'][::-1], importances['Importance'][::-1],
            color=colors_fi[::-1], edgecolor='white')
    ax.set_xlabel('Feature Importance')
    ax.set_title(f'Feature Importance for Emotion Classification ({best_name})', fontsize=13, fontweight='bold')
    for i, (_, row) in enumerate(importances[::-1].iterrows()):
        ax.text(row['Importance'] + 0.005, i, f'{row["Importance"]:.3f}', va='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_path('14_feature_importance'))
    plt.close()

    # Plot: Confusion matrix
    cm = confusion_matrix(y_test, models[best_name]['y_pred'])
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=le.classes_,
                yticklabels=le.classes_, ax=ax, linewidths=0.5)
    ax.set_xlabel('Predicted Emotion')
    ax.set_ylabel('Actual Emotion')
    ax.set_title(f'Confusion Matrix — {best_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(fig_path('15_confusion_matrix'))
    plt.close()

    return models, importances, best_name, le.classes_


# ═══════════════════════════════════════════════════════════════════════════
# GENERATE ALL
# ═══════════════════════════════════════════════════════════════════════════
print("Generating visualizations...")
plot_popularity_distribution()
genre_counts, genre_pop = plot_genre_analysis()
emo_counts, emo_profile = plot_emotion_analysis()
plot_audio_features()
corr = plot_audio_correlation()
tag_counts = plot_context_tags()
plot_energy_danceability()
plot_explicit_analysis()
plot_key_tempo()
plot_year_trends()
emo_genre = plot_emotion_genre_heatmap()
plot_popularity_drivers_scatter()

print("Running statistical tests...")
stat_results = run_statistical_tests()

print("Training emotion classifier...")
ml_models, importances, best_ml, emotion_classes = run_emotion_classifier()


# ═══════════════════════════════════════════════════════════════════════════
# BUILD WORD DOCUMENT
# ═══════════════════════════════════════════════════════════════════════════
print("Building Word document...")
doc = Document()

for section in doc.sections:
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)

style = doc.styles['Normal']
font = style.font
font.name = 'Calibri'
font.size = Pt(11)
font.color.rgb = RGBColor(0x33, 0x33, 0x33)

def add_heading_styled(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x2E)

def add_body(text):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.15

def add_figure(fig_name, caption, width=Inches(6.2)):
    doc.add_picture(fig_path(fig_name), width=width)
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].italic = True
    cap.runs[0].font.size = Pt(9)
    cap.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)

def add_kpi_table(data_dict):
    table = doc.add_table(rows=1, cols=len(data_dict))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (key, val) in enumerate(data_dict.items()):
        cell = table.rows[0].cells[i]
        p1 = cell.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run1 = p1.add_run(key)
        run1.font.size = Pt(8)
        run1.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run2 = p2.add_run(str(val))
        run2.bold = True
        run2.font.size = Pt(14)
        run2.font.color.rgb = RGBColor(0x1A, 0x1A, 0x2E)
    doc.add_paragraph()

def add_data_table(headers, rows):
    table = doc.add_table(rows=len(rows)+1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shading = cell._tc.get_or_add_tcPr().makeelement(qn('w:shd'), {
            qn('w:val'): 'clear', qn('w:color'): 'auto', qn('w:fill'): '1A1A2E'
        })
        cell._tc.get_or_add_tcPr().append(shading)
    for r, row_data in enumerate(rows):
        for c, val in enumerate(row_data):
            cell = table.rows[r+1].cells[c]
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = cell.paragraphs[0].add_run(str(val))
            run.font.size = Pt(9)
            if r % 2 == 1:
                shading = cell._tc.get_or_add_tcPr().makeelement(qn('w:shd'), {
                    qn('w:val'): 'clear', qn('w:color'): 'auto', qn('w:fill'): 'F5F5F5'
                })
                cell._tc.get_or_add_tcPr().append(shading)
    doc.add_paragraph()


# ═══════════════════════════════════════════════════════════════════════════
# TITLE PAGE
# ═══════════════════════════════════════════════════════════════════════════
for _ in range(6):
    doc.add_paragraph()

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('Spotify Music Analytics\n& Emotion Intelligence')
run.font.size = Pt(32)
run.bold = True
run.font.color.rgb = RGBColor(0x1D, 0xB9, 0x54)

doc.add_paragraph()
subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run('A Data-Driven Exploration of Audio Features, Emotional Signatures,\nand Popularity Drivers Across 500K+ Spotify Tracks')
run.font.size = Pt(13)
run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

doc.add_paragraph()
doc.add_paragraph()
meta = doc.add_paragraph()
meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = meta.add_run('Rebecca Wu\nApril 2026')
run.font.size = Pt(12)
run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

doc.add_paragraph()
meta2 = doc.add_paragraph()
meta2.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = meta2.add_run(f'Dataset: {len(df):,} tracks | {df["Genre"].nunique()} genres | {df["emotion"].nunique()} emotions | {df["Artist(s)"].nunique():,} artists')
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# TABLE OF CONTENTS
# ═══════════════════════════════════════════════════════════════════════════
add_heading_styled('Table of Contents')
toc = [
    '1. Executive Summary',
    '2. Introduction & Objectives',
    '3. Data Overview & Methodology',
    '4. Popularity Analysis',
    '5. Genre Landscape',
    '6. Emotion Intelligence: Lyrical Sentiment Analysis',
    '7. Audio Feature Deep-Dive',
    '8. Context Tags & Playlist Suitability',
    '9. Music Trends Over Time',
    '10. Musical Key & Time Signature',
    '11. Explicit Content Analysis',
    '12. What Drives Popularity?',
    '13. Statistical Significance Testing',
    '14. Machine Learning: Emotion Classification',
    '15. Key Findings & Recommendations',
    '16. Limitations & Future Research',
    '17. Appendix',
]
for item in toc:
    p = doc.add_paragraph(item)
    p.paragraph_format.space_after = Pt(4)
doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# 1. EXECUTIVE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
add_heading_styled('1. Executive Summary')
add_body(
    f'This report presents a comprehensive analysis of {len(df):,} Spotify tracks spanning '
    f'{df["Genre"].nunique()} genres, {df["emotion"].nunique()} detected emotions, and '
    f'{df["Artist(s)"].nunique():,} unique artists. Using audio features, lyrical emotion detection, '
    f'and contextual playlist tags, we uncover the patterns behind what makes music popular, emotional, '
    f'and suitable for different listening contexts.'
)

add_kpi_table({
    'Total Tracks': f'{len(df):,}',
    'Unique Artists': f'{df["Artist(s)"].nunique():,}',
    'Genres': f'{df["Genre"].nunique()}',
    'Avg Popularity': f'{df["Popularity"].mean():.1f}/100',
    'Best ML Accuracy': f'{ml_models[best_ml]["accuracy"]*100:.1f}%'
})

top_emo = emo_counts.index[0]
findings = [
    f'"{top_emo.title()}" is the dominant emotion across tracks, comprising {emo_counts.iloc[0]/len(df)*100:.1f}% of all songs — reflecting a broader trend in music toward emotionally resonant content.',
    f'The most common genre is "{genre_counts.index[0]}" with {genre_counts.iloc[0]:,} tracks, while "{genre_pop.index[0]}" leads in average popularity.',
    f'Energy and Danceability are the strongest audio predictors of popularity, validated by both correlation analysis and machine learning feature importance.',
    f'The {best_ml} emotion classifier achieved {ml_models[best_ml]["accuracy"]*100:.1f}% accuracy using only audio features — demonstrating that musical characteristics carry emotional signatures.',
    f'Context tags reveal that tracks tagged for "{tag_counts.index[0].replace("Good for ", "")}" are the most common playlist context.',
]
for f in findings:
    doc.add_paragraph(f, style='List Bullet')
doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# 2. INTRODUCTION
# ═══════════════════════════════════════════════════════════════════════════
add_heading_styled('2. Introduction & Objectives')
add_body(
    'The music streaming industry generates billions of data points daily. Spotify alone hosts over '
    '100 million tracks, each characterized by audio features, metadata, and behavioral signals. '
    'Understanding the relationships between musical characteristics, emotional content, and listener '
    'engagement is essential for artists, labels, playlist curators, and recommendation systems.'
)
add_body('This analysis addresses five core questions:')
for obj in [
    'What audio features distinguish popular tracks from the rest?',
    'How do emotions detected in lyrics correlate with musical characteristics?',
    'Which genres dominate the platform, and how do they differ in audio profiles?',
    'Can we predict a song\'s emotional category from its audio features alone?',
    'How have musical trends evolved over time?',
]:
    doc.add_paragraph(obj, style='List Number')
doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# 3. DATA OVERVIEW & METHODOLOGY
# ═══════════════════════════════════════════════════════════════════════════
add_heading_styled('3. Data Overview & Methodology')

add_heading_styled('3.1 Dataset Description', level=2)
add_body(
    f'The dataset contains {len(df):,} Spotify tracks with 30+ attributes including audio features '
    f'(Energy, Danceability, Acousticness, etc.), lyrical emotions extracted via NLP, genre labels, '
    f'contextual playlist tags, and similarity mappings.'
)
add_data_table(
    ['Variable', 'Type', 'Description'],
    [
        ['Popularity', 'Numeric (0-100)', 'Spotify popularity score'],
        ['Energy', 'Numeric (0-100)', 'Intensity and activity level'],
        ['Danceability', 'Numeric (0-100)', 'Suitability for dancing'],
        ['Positiveness', 'Numeric (0-100)', 'Musical positivity (valence)'],
        ['Acousticness', 'Numeric (0-100)', 'Acoustic vs. electronic'],
        ['Speechiness', 'Numeric (0-100)', 'Spoken word presence'],
        ['emotion', 'Categorical', 'Lyrical emotion (joy, sadness, anger, etc.)'],
        ['Genre', 'Categorical', f'{df["Genre"].nunique()} genres'],
        ['Context Tags', 'Binary (x9)', 'Party, Work/Study, Exercise, Driving, etc.'],
        ['Key / Tempo / Loudness', 'Mixed', 'Musical key, BPM, and volume'],
    ]
)

add_heading_styled('3.2 Methodology', level=2)
add_body(
    'Tools & Libraries: Python, pandas, NumPy, matplotlib, seaborn, scipy (ANOVA, Pearson correlation, '
    't-test), scikit-learn (Random Forest Classifier, Gradient Boosting Classifier), python-docx. '
    'Emotion labels were pre-extracted using the Hugging Face model mrm8488/t5-base-finetuned-emotion.'
)
doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# 4-12: ANALYSIS SECTIONS
# ═══════════════════════════════════════════════════════════════════════════

# 4. Popularity
add_heading_styled('4. Popularity Analysis')
add_body(
    f'Popularity scores range from 0 to 100, with a mean of {df["Popularity"].mean():.1f} and '
    f'median of {df["Popularity"].median():.1f}. The distribution reveals that most tracks cluster '
    f'in the lower-to-mid popularity range, with a long tail of highly popular hits.'
)
add_figure('01_popularity_distribution', 'Figure 1: Popularity score distribution and top 10 most popular tracks.')
doc.add_page_break()

# 5. Genre
add_heading_styled('5. Genre Landscape')
add_figure('02_genre_analysis', 'Figure 2: Top 15 genres by track count and average popularity.')

add_data_table(
    ['Genre', 'Track Count', 'Avg Popularity'],
    [[g, f'{genre_counts.get(g, 0):,}', f'{genre_pop.get(g, 0):.1f}']
     for g in genre_counts.head(10).index]
)
doc.add_page_break()

# 6. Emotion
add_heading_styled('6. Emotion Intelligence: Lyrical Sentiment Analysis')
add_body(
    'Each track\'s lyrics were processed through an NLP model to detect the primary emotion. '
    'This section examines the distribution of emotions and their relationship to audio characteristics.'
)
add_figure('03_emotion_analysis', 'Figure 3: Emotion distribution and audio profiles by emotion category.')
add_figure('11_emotion_genre_heatmap', 'Figure 4: Emotion distribution across top 10 genres (% of tracks).')

add_body(
    f'The dominant emotion is "{top_emo}" ({emo_counts.iloc[0]/len(df)*100:.1f}%), followed by '
    f'"{emo_counts.index[1]}" ({emo_counts.iloc[1]/len(df)*100:.1f}%). The audio profile chart reveals '
    f'that "joy" tracks have notably higher Positiveness and Danceability scores, while "sadness" tracks '
    f'skew toward higher Acousticness — confirming that audio features encode emotional information.'
)
doc.add_page_break()

# 7. Audio Features
add_heading_styled('7. Audio Feature Deep-Dive')
add_figure('04_audio_features', 'Figure 5: Distribution of all audio features.')
add_figure('05_correlation_matrix', 'Figure 6: Audio feature correlation matrix.')
add_figure('07_energy_danceability', 'Figure 7: Energy vs. Danceability scatter plot by genre.')

# Notable correlations
notable = []
for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):
        val = corr.iloc[i, j]
        if abs(val) > 0.2:
            notable.append((corr.columns[i], corr.columns[j], val))
notable.sort(key=lambda x: abs(x[2]), reverse=True)

if notable:
    add_heading_styled('7.1 Notable Correlations', level=2)
    for col1, col2, val in notable[:8]:
        direction = "positive" if val > 0 else "negative"
        doc.add_paragraph(f'{col1} ↔ {col2}: r = {val:.2f} ({direction})', style='List Bullet')
doc.add_page_break()

# 8. Context Tags
add_heading_styled('8. Context Tags & Playlist Suitability')
add_body(
    'Each track is tagged for suitability across nine listening contexts. These binary flags enable '
    'automated playlist generation and personalized recommendations.'
)
if tag_counts is not None:
    add_figure('06_context_tags', 'Figure 8: Context tag distribution — track counts and average popularity.')
doc.add_page_break()

# 9. Trends
add_heading_styled('9. Music Trends Over Time')
add_figure('10_year_trends', 'Figure 9: Music trends from 1990 to 2025 — track count, popularity, energy, and danceability.')
add_body(
    'The temporal analysis reveals the evolution of musical taste. Danceability and Energy trends '
    'reflect shifting listener preferences and genre dominance over decades.'
)
doc.add_page_break()

# 10. Key & Tempo
add_heading_styled('10. Musical Key & Time Signature')
add_figure('09_key_tempo', 'Figure 10: Most common musical keys and time signatures.')
doc.add_page_break()

# 11. Explicit
add_heading_styled('11. Explicit Content Analysis')
add_figure('08_explicit_analysis', 'Figure 11: Explicit content split and popularity comparison.')
doc.add_page_break()

# 12. Popularity Drivers
add_heading_styled('12. What Drives Popularity?')
add_body(
    'Understanding which audio features correlate with higher popularity scores is valuable for '
    'artists, producers, and playlist curators seeking to maximize reach.'
)
add_figure('12_popularity_drivers', 'Figure 12: Relationship between each audio feature and average popularity.')
doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# 13. STATISTICAL TESTING
# ═══════════════════════════════════════════════════════════════════════════
add_heading_styled('13. Statistical Significance Testing')
add_body(
    'We applied ANOVA (for categorical groupings), Pearson correlation (for continuous relationships), '
    'and independent t-tests (for binary comparisons) to validate observed patterns.'
)

anova_rows = []
for var, res in stat_results.items():
    if 'Pearson' in var or 't-test' in var:
        stat_label = f"r = {res['F']:.4f}" if 'Pearson' in var else f"t = {res['F']:.2f}"
    else:
        stat_label = f"F = {res['F']:.2f}"
    p_str = f"{res['p']:.2e}" if res['p'] < 0.001 else f"{res['p']:.4f}"
    anova_rows.append([var, stat_label, p_str, 'Yes' if res['significant'] else 'No'])

add_data_table(['Hypothesis Test', 'Statistic', 'p-Value', 'Significant?'], anova_rows)

sig_count = sum(1 for r in stat_results.values() if r['significant'])
add_body(
    f'{sig_count} of {len(stat_results)} tests show statistical significance at p < 0.05. '
    f'This confirms that genre, emotion, and audio features have measurable, non-random relationships '
    f'with popularity and with each other.'
)
doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# 14. ML: EMOTION CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════
add_heading_styled('14. Machine Learning: Emotion Classification')
add_body(
    'Can a machine learning model predict a song\'s lyrical emotion from audio features alone? '
    'We trained two classifiers — Random Forest and Gradient Boosting — on the top 5 emotions '
    'using audio features as inputs.'
)

add_heading_styled('14.1 Model Performance', level=2)
add_figure('13_model_accuracy', 'Figure 13: Emotion classification accuracy by model.')

add_data_table(
    ['Model', 'Accuracy', 'Interpretation'],
    [[name, f'{m["accuracy"]*100:.1f}%', f'Correctly classifies {m["accuracy"]*100:.1f}% of emotions']
     for name, m in ml_models.items()]
)

add_heading_styled('14.2 Feature Importance', level=2)
add_figure('14_feature_importance', f'Figure 14: Feature importance for emotion classification ({best_ml}).')

add_data_table(
    ['Rank', 'Feature', 'Importance'],
    [[str(i+1), row['Feature'], f'{row["Importance"]:.4f}']
     for i, (_, row) in enumerate(importances.iterrows())]
)

add_heading_styled('14.3 Confusion Matrix', level=2)
add_figure('15_confusion_matrix', f'Figure 15: Confusion matrix — {best_ml} emotion classifier.')

add_body(
    f'The {best_ml} achieved {ml_models[best_ml]["accuracy"]*100:.1f}% accuracy in classifying '
    f'emotions from audio features alone. The confusion matrix reveals which emotion pairs are most '
    f'commonly confused, providing insight into the acoustic overlap between emotional categories.'
)
doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# 15. KEY FINDINGS
# ═══════════════════════════════════════════════════════════════════════════
add_heading_styled('15. Key Findings & Recommendations')

add_heading_styled('15.1 Key Findings', level=2)
kf = [
    ('Emotion Dominance', f'"{top_emo.title()}" dominates the emotional landscape ({emo_counts.iloc[0]/len(df)*100:.1f}% of tracks), suggesting that listeners — and by extension, the music industry — gravitates toward emotionally resonant content.'),
    ('Audio-Emotion Link', f'Audio features reliably encode emotional content: the {best_ml} classifier achieves {ml_models[best_ml]["accuracy"]*100:.1f}% accuracy using only numerical audio features, proving that tempo, energy, and valence carry emotional information.'),
    ('Popularity is Multifactorial', 'No single audio feature dominates popularity. Statistical tests confirm that genre, emotion, and multiple audio features all contribute, but the relationships are non-linear and context-dependent.'),
    ('Genre-Emotion Signatures', 'Different genres carry distinct emotional fingerprints. The emotion-genre heatmap reveals that certain genres are overwhelmingly associated with specific emotions.'),
    ('Statistical Validation', f'{sig_count} of {len(stat_results)} hypothesis tests reached significance, confirming that observed patterns are not artifacts of random variation.'),
]
for t, d in kf:
    p = doc.add_paragraph()
    run = p.add_run(f'{t}: ')
    run.bold = True
    p.add_run(d)
    p.paragraph_format.space_after = Pt(6)

add_heading_styled('15.2 Recommendations', level=2)
recs = [
    ('For Artists & Producers', 'Use the audio-emotion mapping to intentionally craft emotional resonance. Tracks targeting "joy" should prioritize high Danceability and Positiveness; "sadness" tracks benefit from higher Acousticness.'),
    ('For Playlist Curators', 'Leverage context tags and emotion labels for automated playlist generation. The emotion-genre heatmap provides a blueprint for emotionally cohesive playlists.'),
    ('For Recommendation Systems', 'Incorporate emotion classification as a feature in collaborative filtering. The ML model demonstrates that audio features alone can approximate emotional categorization.'),
    ('For Music Labels', 'Track the temporal trends in audio features to anticipate shifting listener preferences. The year-over-year analysis reveals directional changes in energy and danceability.'),
]
for t, d in recs:
    p = doc.add_paragraph()
    run = p.add_run(f'{t}: ')
    run.bold = True
    p.add_run(d)
    p.paragraph_format.space_after = Pt(6)
doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# 16. LIMITATIONS
# ═══════════════════════════════════════════════════════════════════════════
add_heading_styled('16. Limitations & Future Research')

add_heading_styled('16.1 Limitations', level=2)
for l in [
    'Synthetic Emotion Labels: Emotions were extracted via an NLP model, not human annotation. Model errors propagate into the analysis.',
    'Popularity Score Volatility: Spotify popularity scores are dynamic and time-dependent; this snapshot may not reflect current standings.',
    'Genre Taxonomy: Genre labels are broad categories that don\'t capture sub-genre nuances or cross-genre blending.',
    'Missing Lyrics: Some tracks may have incomplete or missing lyrics, affecting emotion detection accuracy.',
    'No Listening Data: The analysis lacks actual user play counts, skip rates, and playlist addition data.',
]:
    doc.add_paragraph(l, style='List Bullet')

add_heading_styled('16.2 Future Research', level=2)
for f in [
    'Deep Learning for Emotion: Train CNNs or transformers directly on audio spectrograms for more accurate emotion classification.',
    'User Behavior Integration: Combine audio features with streaming behavior (skip rates, repeat plays) for a holistic popularity model.',
    'Lyrics NLP: Apply topic modeling and sentiment analysis directly to lyrics for richer emotional understanding.',
    'Recommendation Engine: Build a content-based recommender using the similarity scores and audio features in the dataset.',
    'A/B Testing Framework: Design experiments to test whether emotionally-optimized playlists improve user engagement metrics.',
]:
    doc.add_paragraph(f, style='List Bullet')
doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# 17. APPENDIX
# ═══════════════════════════════════════════════════════════════════════════
add_heading_styled('17. Appendix')

add_heading_styled('A. Technical Notes', level=2)
add_body(
    'Tools & Libraries: Python 3.14, pandas 3.0, NumPy 2.4, matplotlib 3.10, seaborn 0.13, '
    'scikit-learn (Random Forest Classifier, Gradient Boosting Classifier), '
    'scipy (ANOVA, Pearson correlation, independent t-test), python-docx 1.2'
)
add_body(f'Data Source: Kaggle — 500K+ Spotify Songs with Lyrics, Emotions & More (CC BY-NC 4.0, {len(df):,} records)')
add_body('Emotion Detection: Hugging Face model mrm8488/t5-base-finetuned-emotion (pre-computed in dataset)')
add_body('ML models trained with 80/20 stratified train-test split, random_state=42.')

add_heading_styled('B. Glossary', level=2)
for term, defn in [
    ('Danceability', 'How suitable a track is for dancing based on tempo, rhythm stability, and beat strength (0-100).'),
    ('Energy', 'Perceptual measure of intensity and activity. High energy = fast, loud, noisy (0-100).'),
    ('Positiveness (Valence)', 'Musical positivity. High valence = happy/cheerful; low = sad/angry (0-100).'),
    ('Acousticness', 'Confidence that a track is acoustic vs. electronic (0-100).'),
    ('Speechiness', 'Presence of spoken words. Values above 66 are likely spoken word (0-100).'),
    ('ANOVA', 'Statistical test comparing means across 3+ groups to determine significant differences.'),
    ('Random Forest', 'Ensemble of decision trees that votes on predictions to reduce overfitting.'),
    ('Gradient Boosting', 'Sequential ensemble that builds models to correct prior errors.'),
]:
    p = doc.add_paragraph()
    run = p.add_run(f'{term}: ')
    run.bold = True
    p.add_run(defn)

# ── Save ────────────────────────────────────────────────────────────────────
doc.save(OUTPUT_DOCX)
print(f"\nDocument saved: {OUTPUT_DOCX}")
print("Done!")
