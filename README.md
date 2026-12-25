# Spotify Music Analytics & Emotion Intelligence

A data-driven exploration of 551K+ Spotify tracks analyzing audio features, lyrical emotions, genre landscapes, and popularity drivers using statistical testing and machine learning.

## Key Highlights

- **551,443 tracks** across 3,000+ genres, 12 detected emotions, and 9 playlist context tags
- **Emotion classification** from audio features using Random Forest and Gradient Boosting
- **ANOVA, Pearson correlation, and t-tests** on audio features, genres and popularity
- **15 publication-quality visualizations** embedded in a professional report
- **17-section Word document** covering EDA, statistical testing, ML, and strategic recommendations

## Tools & Technologies

| Category | Tools |
|---|---|
| **Language** | Python 3 |
| **Data Analysis** | pandas, NumPy |
| **Visualization** | matplotlib, seaborn |
| **Statistical Testing** | scipy (ANOVA, Pearson correlation, t-test) |
| **Machine Learning** | scikit-learn (Random Forest Classifier, Gradient Boosting Classifier) |
| **NLP (pre-computed)** | Hugging Face (mrm8488/t5-base-finetuned-emotion) |
| **Report Generation** | python-docx |

## Project Structure

```
spotify-music-analytics/
├── README.md
├── spotify_analysis/
│   ├── analyze.py                              # Full analysis pipeline
│   ├── Spotify_Music_Analytics_Report.docx     # Final report
│   └── figures/                                # All generated charts (15 figures)
```

## Dataset

**Source:** [500K+ Spotify Songs with Lyrics, Emotions & More](https://www.kaggle.com/datasets/devdope/900k-spotify) (Kaggle, CC BY-NC 4.0)

To reproduce:
1. Download the dataset from Kaggle and place `spotify_dataset.csv` in the project root
2. Install dependencies: `pip install pandas numpy matplotlib seaborn scipy scikit-learn python-docx`
3. Run: `python spotify_analysis/analyze.py`

## Report Sections

1. Executive Summary
2. Introduction & Objectives
3. Data Overview & Methodology
4. Popularity Analysis
5. Genre Landscape
6. Emotion Intelligence: Lyrical Sentiment Analysis
7. Audio Feature Deep-Dive
8. Context Tags & Playlist Suitability
9. Music Trends Over Time
10. Musical Key & Time Signature
11. Explicit Content Analysis
12. What Drives Popularity?
13. Statistical Significance Testing
14. Machine Learning: Emotion Classification
15. Key Findings & Recommendations
16. Limitations & Future Research
17. Appendix

## Key Findings

- **Joy is the most common emotion** (37.9% of tracks), followed by sadness (31.0%)
- **Audio features encode emotions** — the ML classifier predicts lyrical emotion with 44.5% accuracy, only modestly better than always guessing joy
- **Audio features barely explain popularity.** Danceability (r = 0.108) and energy (r = 0.047) account for about 1.2% and 0.2% of its variation
- **Genre-emotion signatures** exist — different genres carry distinct emotional fingerprints
- **Significant does not mean important.** With 551,000 tracks, even tiny differences pass a significance test

*Corrected December 2026. The Word report still describes energy and danceability as popularity drivers; the figures above replace that reading.*

## Author

Rebecca Wu
