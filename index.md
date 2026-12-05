---
layout: default
title: Are Explicit Songs More Energetic?
---

# Are Explicit Songs More Energetic Than Non-Explicit Songs?

**Lawrence Liu** · UC San Diego · DSC 80 Final Project

## Introduction

Spotify provides audio features and metadata for 114,000 tracks across 114 genres. I wanted to find out whether songs marked as explicit tend to have higher energy than songs without explicit content. This is interesting because explicit content is usually discussed in terms of lyrics, but I wanted to see whether it is also related to the sound of a track.

My research question is: **Are explicit songs more energetic than non-explicit songs?** I use five genres from my checkpoints: pop, rock, hip-hop, classical, and ambient. The main columns are `explicit` (whether the track contains explicit content), `energy` (Spotify's measure of perceived intensity and activity), and `track_genre` (the genre label).

## Data Cleaning and Exploratory Data Analysis

The original dataset has 114,000 rows and 22 columns. I removed the extra `Unnamed: 0` index column and selected the five genres used in my checkpoints. This gives 5,000 rows, with 1,000 rows per genre. I kept rows with missing `tempo` because tempo is not needed for the energy comparison. I also found repeated Spotify track IDs across genre labels. I kept the rows for the descriptive analysis so the results match my checkpoints, but removed repeated IDs before training the prediction models to avoid the same track appearing in both the training and test sets.

Here are the first five rows of the cleaned subset (showing the columns most relevant to this project):

| track_name     | artists              | track_genre   | explicit   |   energy |   danceability |
|:---------------|:---------------------|:--------------|:-----------|---------:|---------------:|
| K.             | Cigarettes After Sex | ambient       | False      |    0.4   |          0.454 |
| Kiss It Off Me | Cigarettes After Sex | ambient       | True       |    0.298 |          0.521 |
| Apocalypse     | Cigarettes After Sex | ambient       | False      |    0.467 |          0.37  |
| Cry            | Cigarettes After Sex | ambient       | False      |    0.399 |          0.406 |
| Sweet          | Cigarettes After Sex | ambient       | False      |    0.511 |          0.45  |

### Energy distribution

<iframe src="assets/energy-distribution.html" width="100%" height="520" frameborder="0"></iframe>

The energy distributions overlap, but explicit songs tend to have higher energy values overall.

### Relationship between explicit status and energy

<iframe src="assets/energy-by-explicit.html" width="100%" height="520" frameborder="0"></iframe>

The median energy for explicit tracks is higher than the median for non-explicit tracks. There is still overlap, so energy alone does not determine whether a song is explicit.

### Energy by genre and explicit status

| track_genre   |   Non-explicit mean energy |   Explicit mean energy |
|:--------------|---------------------------:|-----------------------:|
| ambient       |                      0.237 |                  0.313 |
| classical     |                      0.19  |                nan     |
| hip-hop       |                      0.703 |                  0.64  |
| pop           |                      0.603 |                  0.647 |
| rock          |                      0.675 |                  0.78  |

The table shows that the selected genres have different energy levels and different proportions of explicit songs. This is why I kept genre in mind when interpreting the overall result.

## Assessment of Missingness

The full dataset has 22,114 missing values in `tempo` (about 19.4%). The columns `artists`, `album_name`, and `track_name` each have one missing value, all on the same row.

I used permutation tests to compare missingness with observed columns. For `tempo`, the missingness is associated with `track_genre` (p-value about 0.002) and `energy` (p-value about 0.001), but not with `popularity` (p-value about 0.738). This is evidence against MCAR and is consistent with MAR with respect to observed genre and energy.

<iframe src="assets/missingness-energy.html" width="100%" height="520" frameborder="0"></iframe>

The three text columns each have only one missing value. Their tests do not show clear associations with popularity or genre, but the sample size is too small to make a strong conclusion. I leave these values missing because they are not needed for this project.

For the NMAR discussion, tempo could still be NMAR if Spotify's audio-analysis process is more likely to fail when a track has an unclear or unusual rhythmic pattern that is not fully measured by the available columns. Audio-analysis confidence or the original audio could help explain the missingness. I cannot prove NMAR from the dataset alone.

## Hypothesis Testing

- **Null hypothesis:** Explicit and non-explicit songs have the same average energy score within the five selected genres.
- **Alternative hypothesis:** Explicit songs have a higher average energy score than non-explicit songs.
- **Test statistic:** Mean energy of explicit songs minus mean energy of non-explicit songs.
- **Significance level:** 0.05.

The mean energy is **0.650696** for explicit songs and **0.462398** for non-explicit songs. The observed difference is **0.188299**. I used 5,000 permutations, and the p-value was **0.0002**. Since this is below 0.05, I reject the null hypothesis. The data provide evidence that explicit songs have higher average energy overall across the five selected genres. However, this difference may also be related to the distribution of genres, since different genres have different energy levels. This is an association, not proof that explicit content causes higher energy.

<iframe src="assets/hypothesis-permutation.html" width="100%" height="520" frameborder="0"></iframe>

## Framing a Prediction Problem

I predict whether a track is explicit using audio features. This is a binary classification problem, and the response variable is `explicit`. At prediction time, I assume audio features are available but the explicit label is not known. I use F1-score because explicit tracks are a minority in the selected genres, so accuracy by itself could hide poor performance on the positive class.

## Baseline Model

My baseline model is a Decision Tree Classifier using three quantitative features: `energy`, `danceability`, and `speechiness`. I used a stratified 80/20 train/test split. The baseline model had an F1-score of **0.5402** and an accuracy of **0.9159**. The baseline gives a starting point, but its F1-score shows that it still misses some explicit tracks.

## Final Model

My final model is a Random Forest Classifier. I added `acousticness` and `instrumentalness`, and engineered three features: `energy_danceability`, `vocal_presence`, and `speech_energy`. These features represent combinations of audio characteristics that may help distinguish tracks.

I used a 3-fold `GridSearchCV` with F1-score to tune the number of trees, maximum depth, minimum samples per leaf, and maximum features. The selected settings were 100 trees, maximum depth 12, minimum samples per leaf 2, and `sqrt` features at each split.

The final model achieved an F1-score of **0.6163** and accuracy of **0.9306** on the same held-out test set. Its F1-score improved from 0.5402 to 0.6163 compared with the baseline.

## Fairness Analysis

I compared the final model's F1-score for hip-hop and pop tracks. The null hypothesis is that the two groups have the same F1-score, and the alternative hypothesis is that the hip-hop F1-score is higher. The test statistic is F1(hip-hop) minus F1(pop), and I used a one-sided permutation test with a significance level of 0.05.

The final model's F1-score was **0.7077** for hip-hop and **0.3750** for pop, a difference of about **0.3327**. The permutation p-value was about **0.001**, which is below 0.05. I reject the null hypothesis and find evidence that the model performs differently for these two genres. One possible reason is that the groups have different proportions of explicit songs and different audio patterns. This comparison is limited to these two genres and this test split.

## Conclusion

In this project, I found evidence that explicit songs have higher average energy than non-explicit songs in the five selected genres. I also built a model that predicts explicit content from audio features. The final Random Forest improved on the Decision Tree baseline, but its performance was not the same for hip-hop and pop tracks. The results show that audio features can be useful, but they do not capture every difference between music genres.
