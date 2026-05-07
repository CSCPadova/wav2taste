# Inter-annotator Pearson Correlation per Taste Dimension

Source: [zenodo/data.csv](zenodo/data.csv)

## Design

- **Participants:** 49
- **Dishes:** 20 (each labeled with one canonical taste group: Salty, Sweet, Sour, Bitter, Spicy)
- **Taste dimensions rated per dish:** 5 (Salty, Sweet, Sour, Bitter, Spicy)
- **Rating scale:** Likert 1–7
- **Sparsity:** each participant rated 10 of the 20 dishes, yielding 17–32 raters per dish (490 dish-level ratings; 2,450 cells across the five taste dimensions).

Column suffix `_1..._5` on each dish maps to taste indices 1=Salty, 2=Sweet, 3=Sour, 4=Bitter, 5=Spicy (per [notebooks/04-perceptual-experiment.qmd:340-348](notebooks/04-perceptual-experiment.qmd#L340-L348)).

## Method

For each taste dimension separately:

1. Ratings were rescaled from Likert 1–7 to the unit interval via `(x − 1) / 6`. Pearson r is invariant under linear rescaling, so this does not alter the correlation values; it only places the ratings on a 0–1 scale per the request.
2. Two estimators were computed and aggregated using Fisher z-transform averaging (back-transformed via `tanh`), which is the standard way to combine correlation coefficients:
   - **Leave-one-out (rater vs. group mean):** for each rater, Pearson r between that rater's ratings and the mean ratings of the remaining raters on the dishes both have rated. Requires ≥ 3 shared dishes per rater.
   - **Pairwise:** for every pair of raters, Pearson r over the dishes both rated. Requires ≥ 3 shared dishes per pair.

Pearson r is naturally bounded in [−1, 1]; all observed values are positive and fall within [0, 1].

## Results

### Leave-one-out (each rater vs. mean of remaining raters)

| Taste  | r (Fisher mean) | r (median) | n raters |
|--------|-----------------|------------|----------|
| Salty  | 0.487           | 0.481      | 49       |
| Sweet  | 0.653           | 0.626      | 49       |
| Sour   | 0.708           | 0.712      | 49       |
| Bitter | 0.556           | 0.567      | 49       |
| Spicy  | 0.611           | 0.594      | 47       |

### Pairwise (each rater pair, on shared dishes)

| Taste  | r (Fisher mean) | r (median) | n pairs |
|--------|-----------------|------------|---------|
| Salty  | 0.308           | 0.291      | 1074    |
| Sweet  | 0.574           | 0.504      | 1059    |
| Sour   | 0.596           | 0.567      | 1097    |
| Bitter | 0.435           | 0.351      | 1033    |
| Spicy  | 0.508           | 0.469      | 993     |

## Interpretation

The leave-one-out estimator is uniformly higher than the pairwise estimator because the per-dish group mean is a more stable signal than any single rater's vector, reducing noise in the comparison.

Both estimators agree on the ranking of agreement across taste dimensions:

- **Highest agreement:** Sour and Sweet
- **Intermediate agreement:** Spicy and Bitter
- **Lowest agreement:** Salty

Salty consistently shows the weakest inter-annotator consistency, which is in line with prior cross-modal work suggesting that salty associations are more idiosyncratic than the other basic tastes.
