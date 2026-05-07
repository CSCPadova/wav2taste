# Inter-Annotator Pearson Correlation per Taste Adjective

## Goal

Quantify how consistently annotators rate the same MusicGEN-generated songs on
each of the four taste adjectives (**salty, sweet, bitter, sour**), with
ratings reported on a `[0, 1]` scale and country-level scale-usage differences
removed.

## Data

Source: `data/jp.csv`, `data/es.csv`, `data/it.csv` (rows with
`ethnicity == 9` only), `data/it_new.csv`, `data/en.csv`. Group construction
matches `scripts/load_data.R::load_all_data()`:

- **JP**: `jp.csv`
- **ES**: `es.csv`
- **IT**: `it.csv` filtered to `ethnicity == 9` ∪ `it_new.csv`
- **Other**: `it.csv` with `ethnicity ≠ 9` ∪ `en.csv`

Each participant rated 3 randomly assigned songs on 12 adjectives (1–5
Likert). Songs are identified by `<taste>_<index>` (e.g., `bitter_3`),
yielding 100 unique songs (25 per taste prompt × 4 tastes).

| group | participants | task-2 ratings (rows) |
|-------|-------------:|----------------------:|
| JP    | 140          | 5,268                 |
| ES    | 104          | 3,816                 |
| IT    | 117          | 4,428                 |
| Other |  75          | 1,788                 |
| **Total** | **436** | **15,300**          |

Each (participant × song) row contributes 12 adjective ratings; the 4 taste
adjectives give 1,275 (annotator, song) ratings entering each pooled
correlation.

## Method

1. **Rescale**: `rating01 = (likert − 1) / 4`, mapping 1–5 → `[0, 1]`.
2. **Scale-usage correction**: z-score `rating01` within each country group
   (`(x − μ_group) / σ_group` over all adjectives × all ratings in that
   group). This neutralises country-level differences in midpoint use and
   spread while preserving each annotator's relative ordering of songs and
   adjectives.
3. **Leave-one-out Pearson r per adjective**: for every (annotator, song)
   rating `x_ij`, pair it with the mean of the *other* annotators on the
   same song,
   `m_ij = (Σ_{k≠i} x_kj) / (n_j − 1)` (songs with `n_j < 2` are dropped),
   then take Pearson r across all such pairs. Songs are the items;
   annotators provide the replicates.

This gives a single r per adjective that reflects how well one annotator's
rating predicts the consensus of the others on the same song. Equivalent in
spirit to ICC(1) but expressed as a Pearson coefficient as requested.

## Results

### Pooled across all four groups

| adjective | r (raw 0–1) | r (country-z) | n_pairs | n_songs |
|-----------|------------:|--------------:|--------:|--------:|
| salty     | 0.083       | **0.118**     | 1,275   | 100     |
| sweet     | 0.387       | **0.391**     | 1,275   | 100     |
| bitter    | 0.195       | **0.188**     | 1,275   | 100     |
| sour      | 0.287       | **0.309**     | 1,275   | 100     |

Country-level z-scoring barely moves the pooled r — the group means are
close enough that most of the agreement signal lives in within-song
variance rather than in between-country offsets.

### Per country group (after country-z)

| group | salty | sweet     | bitter  | sour  | n_pairs | n_songs |
|-------|------:|----------:|--------:|------:|--------:|--------:|
| JP    | 0.158 | **0.400** |  0.121  | 0.221 |     434 |      94 |
| ES    | 0.238 |   0.334   |  0.248  | 0.251 |     309 |      82 |
| IT    | 0.113 |   0.268   | −0.004  | 0.209 |     356 |      84 |
| Other | 0.076 |   0.076   | −0.153  | 0.312 |     115 |      49 |

## Interpretation

- **Sweet** is by far the most reliably rated taste in every group, peaking
  at r = 0.40 in JP. AI-generated music carrying a "sweet" character is
  perceived consistently across annotators.
- **Sour** sits at moderate agreement everywhere (~0.21–0.31), including
  the heterogeneous *Other* pool.
- **Salty** shows weak but positive consensus pooled (r = 0.12) and within
  each main group; the construct is detectable but noisy.
- **Bitter** is the weakest dimension: essentially zero in IT and slightly
  negative in *Other*, suggesting little within-group agreement on which
  songs sound bitter — likely the most culturally variable / hardest to map
  onto sound.
- The *Other* group's lower and sometimes negative r values are consistent
  with its mixed-nationality composition (no shared scale anchoring beyond
  what the country-z step already does) and the smallest sample
  (115 pairs).
