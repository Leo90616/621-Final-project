# Final results

Model `deepseek-ai/deepseek-coder-1.3b-base` with greedy decoding; prompt budget 2048 tokens (in-file code ≤ 1024); 1,400 cross-file RepoBench-Python v1.1 tasks; conditions: No retrieval, Other repository (control), Random, BM25, Dense (UniXcoder), Hybrid (RRF), Oracle. EM = exact match of the first generated code line. p-values: exact McNemar, Holm-adjusted within each pre-set family.

## Answers at a glance

- Without retrieval the model completes **22.29%** of lines exactly.
- BM25: 27.50%.
- Dense (UniXcoder): 27.21%.
- Hybrid (RRF): 27.64%.
- Oracle: 28.50%.
- **Ranking quality: no significant effect.** No method beats random order of the same snippets; the data rule out gains larger than 2.5 points.
- **This repository's code helps even without ranking:** random snippets from the task's own repository beat other repositories' snippets by 3.93 points.
- **Code from other repositories does not help** (+0.07 [-0.64, +0.86] points vs no retrieval), so the gain needs this repository's code.
- **BM25, dense and hybrid are statistically tied;** the 95% CIs rule out differences larger than 1.3 points between any two of them.

## The research question and the controls

Reading rules fixed before this run (midterm review): methods > random → ranking quality matters; random > other repository → this repository's code helps even unranked; random ≈ other repository → the gain comes from adding code at all.

| question                                         | comparison                                 | EM diff, pts [95% CI]   | p (Holm)   | answer                               |
|:-------------------------------------------------|:-------------------------------------------|:------------------------|:-----------|:-------------------------------------|
| Does ranking quality matter?                     | BM25 vs Random                             | +1.21 [+0.07, +2.36]    | 0.100      | no significant difference            |
| Does ranking quality matter?                     | Dense (UniXcoder) vs Random                | +0.93 [-0.21, +2.07]    | 0.142      | no significant difference            |
| Does ranking quality matter?                     | Hybrid (RRF) vs Random                     | +1.36 [+0.21, +2.50]    | 0.088      | no significant difference            |
| Does this repository's code help, even unranked? | Random vs Other repository (control)       | +3.93 [+2.57, +5.36]    | <0.001     | yes: Random is higher by 3.93 points |
| Does any extra code help (format/length)?        | Other repository (control) vs No retrieval | +0.07 [-0.64, +0.86]    | 1.000      | no significant difference            |
| Do BM25, dense and hybrid differ?                | BM25 vs Dense (UniXcoder)                  | +0.29 [-0.71, +1.21]    | 1.000      | no significant difference            |
| Do BM25, dense and hybrid differ?                | BM25 vs Hybrid (RRF)                       | -0.14 [-0.86, +0.57]    | 1.000      | no significant difference            |
| Do BM25, dense and hybrid differ?                | Dense (UniXcoder) vs Hybrid (RRF)          | -0.43 [-1.29, +0.43]    | 1.000      | no significant difference            |
| How much room is left above each method?         | Oracle vs BM25                             | +1.00 [+0.07, +2.00]    | 0.119      | no significant difference            |
| How much room is left above each method?         | Oracle vs Dense (UniXcoder)                | +1.29 [+0.29, +2.36]    | 0.060      | no significant difference            |
| How much room is left above each method?         | Oracle vs Hybrid (RRF)                     | +0.86 [-0.14, +1.86]    | 0.126      | no significant difference            |

### How precise are these comparisons?

'Detectable at 80% power' is the smallest difference a McNemar test on this many tasks finds 4 times out of 5, given how often the two conditions disagree (Connor, 1987; before Holm correction).

| comparison                        | tasks   | tasks that disagree %   | EM diff, pts [95% CI]   | largest difference the CI allows (pts)   | detectable at 80% power (pts)   | tasks needed for 80% power at this diff   |
|:----------------------------------|:--------|:------------------------|:------------------------|:-----------------------------------------|:--------------------------------|:------------------------------------------|
| BM25 vs Dense (UniXcoder)         | 1400    | 3.43                    | +0.29 [-0.71, +1.21]    | 1.21                                     | 1.39                            | 32,963                                    |
| BM25 vs Hybrid (RRF)              | 1400    | 2.0                     | -0.14 [-0.86, +0.57]    | 0.86                                     | 1.06                            | 76,917                                    |
| Dense (UniXcoder) vs Hybrid (RRF) | 1400    | 2.86                    | -0.43 [-1.29, +0.43]    | 1.29                                     | 1.26                            | 12,207                                    |
| BM25 vs Random                    | 1400    | 4.79                    | +1.21 [+0.07, +2.36]    | 2.36                                     | 1.64                            | 2,545                                     |
| Dense (UniXcoder) vs Random       | 1400    | 4.79                    | +0.93 [-0.21, +2.07]    | 2.07                                     | 1.64                            | 4,354                                     |
| Hybrid (RRF) vs Random            | 1400    | 4.93                    | +1.36 [+0.21, +2.50]    | 2.5                                      | 1.66                            | 2,098                                     |

## Q1. Retrieval quality (RepoBench-R)

985 cross-file tasks with ≥ 5 candidates; query = last 3 lines; encoder = unixcoder. p-values: exact McNemar on Hit@1 vs BM25, Holm-adjusted.

### all cross-file

| method         | n   | hit@1   | hit@1 95% CI   | hit@3   | hit@5   | mrr   | mrr 95% CI     | hit@1 wins/losses vs bm25   | Δmrr vs bm25            | p (Holm)   |
|:---------------|:----|:--------|:---------------|:--------|:--------|:------|:---------------|:----------------------------|:------------------------|:-----------|
| dense          | 985 | 27.51   | [24.77, 30.25] | 57.66   | 70.86   | 46.77 | [44.58, 49.0]  | 129/111                     | +1.88 [-0.33, +4.10]    | 0.545      |
| hybrid         | 985 | 26.9    | [24.16, 29.64] | 57.46   | 73.71   | 47.19 | [45.05, 49.35] | 61/49                       | +2.29 [+0.95, +3.62]    | 0.545      |
| bm25           | 985 | 25.69   | [22.94, 28.43] | 53.3    | 70.86   | 44.89 | [42.72, 47.09] |                             |                         |            |
| jaccard        | 985 | 16.35   | [14.11, 18.68] | 41.42   | 62.54   | 36.04 | [34.12, 37.96] | 98/190                      | -8.85 [-11.57, -6.21]   | <0.001     |
| edit           | 985 | 12.49   | [10.46, 14.52] | 36.45   | 58.98   | 32.24 | [30.46, 33.99] | 89/219                      | -12.66 [-15.46, -9.86]  | <0.001     |
| dense-codebert | 985 | 12.18   | [10.15, 14.21] | 35.03   | 57.66   | 31.81 | [30.02, 33.6]  | 86/219                      | -13.08 [-15.82, -10.36] | <0.001     |
| random         | 985 | 10.86   | [8.93, 12.89]  | 34.21   | 55.63   | 30.58 | [28.9, 32.33]  | 72/218                      | -14.31 [-16.90, -11.72] | <0.001     |

### cross_file_first

| method         | n   | hit@1   | hit@1 95% CI   | hit@3   | hit@5   | mrr   | mrr 95% CI     | hit@1 wins/losses vs bm25   | Δmrr vs bm25           | p (Holm)   |
|:---------------|:----|:--------|:---------------|:--------|:--------|:------|:---------------|:----------------------------|:-----------------------|:-----------|
| dense          | 489 | 26.79   | [22.9, 30.67]  | 58.69   | 73.01   | 46.74 | [43.61, 49.82] | 64/46                       | +4.28 [+1.19, +7.32]   | 0.209      |
| hybrid         | 489 | 25.15   | [21.27, 29.04] | 56.24   | 73.62   | 46.07 | [43.03, 49.08] | 28/18                       | +3.62 [+1.82, +5.40]   | 0.209      |
| bm25           | 489 | 23.11   | [19.43, 26.99] | 50.31   | 69.73   | 42.46 | [39.49, 45.45] |                             |                        |            |
| jaccard        | 489 | 14.11   | [11.04, 17.38] | 39.67   | 61.35   | 34.24 | [31.71, 36.99] | 48/92                       | -8.21 [-11.98, -4.32]  | <0.001     |
| edit           | 489 | 12.88   | [10.02, 15.95] | 37.22   | 58.49   | 32.4  | [29.87, 35.05] | 49/99                       | -10.06 [-13.95, -6.11] | <0.001     |
| dense-codebert | 489 | 12.27   | [9.41, 15.13]  | 34.76   | 59.51   | 31.86 | [29.33, 34.38] | 47/100                      | -10.60 [-14.50, -6.62] | <0.001     |
| random         | 489 | 10.84   | [8.18, 13.7]   | 33.74   | 56.65   | 30.56 | [28.15, 33.01] | 38/98                       | -11.89 [-15.45, -8.30] | <0.001     |

### cross_file_random

| method         | n   | hit@1   | hit@1 95% CI   | hit@3   | hit@5   | mrr   | mrr 95% CI     | hit@1 wins/losses vs bm25   | Δmrr vs bm25            | p (Holm)   |
|:---------------|:----|:--------|:---------------|:--------|:--------|:------|:---------------|:----------------------------|:------------------------|:-----------|
| hybrid         | 496 | 28.63   | [24.6, 32.66]  | 58.67   | 73.79   | 48.28 | [45.18, 51.34] | 33/31                       | +0.99 [-1.04, +2.98]    | 1.000      |
| dense          | 496 | 28.23   | [24.39, 32.26] | 56.65   | 68.75   | 46.8  | [43.66, 49.96] | 65/65                       | -0.50 [-3.80, +2.68]    | 1.000      |
| bm25           | 496 | 28.23   | [24.19, 32.26] | 56.25   | 71.98   | 47.29 | [44.2, 50.4]   |                             |                         |            |
| jaccard        | 496 | 18.55   | [15.12, 21.98] | 43.15   | 63.71   | 37.81 | [34.95, 40.65] | 50/98                       | -9.48 [-13.29, -5.73]   | <0.001     |
| dense-codebert | 496 | 12.1    | [9.27, 15.12]  | 35.28   | 55.85   | 31.76 | [29.34, 34.31] | 39/119                      | -15.53 [-19.45, -11.66] | <0.001     |
| edit           | 496 | 12.1    | [9.27, 15.12]  | 35.69   | 59.48   | 32.08 | [29.61, 34.6]  | 40/120                      | -15.22 [-19.12, -11.31] | <0.001     |
| random         | 496 | 10.89   | [8.27, 13.71]  | 34.68   | 54.64   | 30.59 | [28.27, 33.08] | 34/120                      | -16.70 [-20.43, -13.06] | <0.001     |

### By difficulty (easy = 5–9 candidates, hard = 10+)

| split             | difficulty   | method         | n   | hit@1   | hit@3   | hit@5   | mrr   |
|:------------------|:-------------|:---------------|:----|:--------|:--------|:--------|:------|
| all               | all          | bm25           | 985 | 25.69   | 53.3    | 70.86   | 44.89 |
| all               | all          | dense          | 985 | 27.51   | 57.66   | 70.86   | 46.77 |
| all               | all          | dense-codebert | 985 | 12.18   | 35.03   | 57.66   | 31.81 |
| all               | all          | edit           | 985 | 12.49   | 36.45   | 58.98   | 32.24 |
| all               | all          | hybrid         | 985 | 26.9    | 57.46   | 73.71   | 47.19 |
| all               | all          | jaccard        | 985 | 16.35   | 41.42   | 62.54   | 36.04 |
| all               | all          | random         | 985 | 10.86   | 34.21   | 55.63   | 30.58 |
| all               | all          | random(x100)   | 985 | 11.36   | 33.93   | 56.19   | 30.87 |
| cross_file_first  | easy         | bm25           | 256 | 30.47   | 62.11   | 85.16   | 51.02 |
| cross_file_first  | easy         | dense          | 256 | 34.77   | 70.7    | 87.89   | 55.55 |
| cross_file_first  | easy         | dense-codebert | 256 | 15.62   | 46.88   | 79.3    | 39.26 |
| cross_file_first  | easy         | edit           | 256 | 16.41   | 47.27   | 75.78   | 38.94 |
| cross_file_first  | easy         | hybrid         | 256 | 30.47   | 68.75   | 88.28   | 53.91 |
| cross_file_first  | easy         | jaccard        | 256 | 16.41   | 48.05   | 79.69   | 40.16 |
| cross_file_first  | easy         | random         | 256 | 16.02   | 47.27   | 77.73   | 38.89 |
| cross_file_first  | easy         | random(x100)   | 256 | 15.23   | 45.66   | 75.72   | 38.31 |
| cross_file_first  | hard         | bm25           | 233 | 15.02   | 37.34   | 52.79   | 33.05 |
| cross_file_first  | hard         | dense          | 233 | 18.03   | 45.49   | 56.65   | 37.06 |
| cross_file_first  | hard         | dense-codebert | 233 | 8.58    | 21.46   | 37.77   | 23.72 |
| cross_file_first  | hard         | edit           | 233 | 9.01    | 26.18   | 39.48   | 25.21 |
| cross_file_first  | hard         | hybrid         | 233 | 19.31   | 42.49   | 57.51   | 37.47 |
| cross_file_first  | hard         | jaccard        | 233 | 11.59   | 30.47   | 41.2    | 27.74 |
| cross_file_first  | hard         | random         | 233 | 5.15    | 18.88   | 33.48   | 21.41 |
| cross_file_first  | hard         | random(x100)   | 233 | 7.38    | 21.41   | 35.48   | 23.06 |
| cross_file_random | easy         | bm25           | 255 | 31.37   | 66.27   | 84.31   | 52.87 |
| cross_file_random | easy         | dense          | 255 | 31.37   | 69.02   | 82.75   | 52.98 |
| cross_file_random | easy         | dense-codebert | 255 | 16.86   | 50.98   | 78.43   | 40.9  |
| cross_file_random | easy         | edit           | 255 | 15.69   | 49.8    | 79.22   | 40.08 |
| cross_file_random | easy         | hybrid         | 255 | 31.76   | 72.55   | 86.67   | 54.87 |
| cross_file_random | easy         | jaccard        | 255 | 23.92   | 54.9    | 80.39   | 45.76 |
| cross_file_random | easy         | random         | 255 | 15.29   | 49.41   | 74.12   | 38.66 |
| cross_file_random | easy         | random(x100)   | 255 | 15.16   | 45.49   | 75.24   | 38.11 |
| cross_file_random | hard         | bm25           | 241 | 24.9    | 45.64   | 58.92   | 41.4  |
| cross_file_random | hard         | dense          | 241 | 24.9    | 43.57   | 53.94   | 40.26 |
| cross_file_random | hard         | dense-codebert | 241 | 7.05    | 18.67   | 31.95   | 22.09 |
| cross_file_random | hard         | edit           | 241 | 8.3     | 20.75   | 38.59   | 23.61 |
| cross_file_random | hard         | hybrid         | 241 | 25.31   | 43.98   | 60.17   | 41.32 |
| cross_file_random | hard         | jaccard        | 241 | 12.86   | 30.71   | 46.06   | 29.4  |
| cross_file_random | hard         | random         | 241 | 6.22    | 19.09   | 34.02   | 22.05 |
| cross_file_random | hard         | random(x100)   | 241 | 7.08    | 21.34   | 35.33   | 22.87 |

## Q2. Completion accuracy (RepoBench-P), budget 2048

### All conditions vs no retrieval

| condition   | n    | EM    | EM 95% CI      | ES    | gold in prompt %   | snippets   | prompt tokens   | EM wins/losses vs none   | ΔES vs none          | p (Holm)   |
|:------------|:-----|:------|:---------------|:------|:-------------------|:-----------|:----------------|:-------------------------|:---------------------|:-----------|
| oracle      | 1400 | 28.5  | [26.14, 30.93] | 64.01 | 99.86              | 2.94       | 1977            | 111/24                   | +4.19 [+3.15, +5.24] | <0.001     |
| hybrid      | 1400 | 27.64 | [25.36, 30.0]  | 62.95 | 60.43              | 3.05       | 1977            | 100/25                   | +3.13 [+2.13, +4.12] | <0.001     |
| bm25        | 1400 | 27.5  | [25.14, 29.86] | 63.13 | 54.14              | 2.68       | 1977            | 95/22                    | +3.30 [+2.32, +4.28] | <0.001     |
| dense       | 1400 | 27.21 | [24.93, 29.57] | 62.84 | 68.14              | 3.72       | 1978            | 89/20                    | +3.02 [+2.05, +3.98] | <0.001     |
| random      | 1400 | 26.29 | [24.07, 28.57] | 61.95 | 52.21              | 3.57       | 1978            | 76/20                    | +2.13 [+1.25, +3.03] | <0.001     |
| other_repo  | 1400 | 22.36 | [20.21, 24.57] | 59.6  | 0.0                | 3.56       | 1961            | 15/14                    | -0.22 [-0.83, +0.37] | 1.000      |
| none        | 1400 | 22.29 | [20.14, 24.5]  | 59.82 | 0.0                | 0.0        | 824             |                          |                      |            |

### Exact match by task type (exploratory)

| condition   | cross_file_first   | cross_file_random   | all   |
|:------------|:-------------------|:--------------------|:------|
| oracle      | 22.29              | 34.71               | 28.5  |
| hybrid      | 21.29              | 34.0                | 27.64 |
| bm25        | 20.86              | 34.14               | 27.5  |
| dense       | 20.57              | 33.86               | 27.21 |
| random      | 20.43              | 32.14               | 26.29 |
| other_repo  | 14.86              | 29.86               | 22.36 |
| none        | 15.0               | 29.57               | 22.29 |

### All pre-set pairwise comparisons

| family                         | comparison           | n    | EM diff (pts)   | 95% CI         | wins/losses   | p (Holm)   |
|:-------------------------------|:---------------------|:-----|:----------------|:---------------|:--------------|:-----------|
| 1. sparse vs dense vs hybrid   | bm25 vs dense        | 1400 | +0.29           | [-0.71, +1.21] | 26/22         | 1.000      |
| 1. sparse vs dense vs hybrid   | bm25 vs hybrid       | 1400 | -0.14           | [-0.86, +0.57] | 13/15         | 1.000      |
| 1. sparse vs dense vs hybrid   | dense vs hybrid      | 1400 | -0.43           | [-1.29, +0.43] | 17/23         | 1.000      |
| 2. retriever vs random ranking | bm25 vs random       | 1400 | +1.21           | [+0.07, +2.36] | 42/25         | 0.100      |
| 2. retriever vs random ranking | dense vs random      | 1400 | +0.93           | [-0.21, +2.07] | 40/27         | 0.142      |
| 2. retriever vs random ranking | hybrid vs random     | 1400 | +1.36           | [+0.21, +2.50] | 44/25         | 0.088      |
| 3. oracle vs retriever         | oracle vs bm25       | 1400 | +1.00           | [+0.07, +2.00] | 31/17         | 0.119      |
| 3. oracle vs retriever         | oracle vs dense      | 1400 | +1.29           | [+0.29, +2.36] | 36/18         | 0.060      |
| 3. oracle vs retriever         | oracle vs hybrid     | 1400 | +0.86           | [-0.14, +1.86] | 32/20         | 0.126      |
| 3. oracle vs retriever         | oracle vs random     | 1400 | +2.21           | [+0.93, +3.50] | 56/25         | 0.003      |
| 4. which code helps            | random vs other_repo | 1400 | +3.93           | [+2.57, +5.36] | 78/23         | <0.001     |
| 4. which code helps            | other_repo vs none   | 1400 | +0.07           | [-0.64, +0.86] | 15/14         | 1.000      |

### Retrieval to generation

| condition   | n    | gold@1 %   | gold in prompt %   | EM if gold in   | EM if gold out   | EM    |
|:------------|:-----|:-----------|:-------------------|:----------------|:-----------------|:------|
| oracle      | 1398 | 100.0      | 100.0              | 28.54           |                  | 28.54 |
| hybrid      | 1398 | 30.9       | 60.52              | 30.85           | 22.83            | 27.68 |
| bm25        | 1398 | 29.69      | 54.22              | 31.13           | 23.28            | 27.54 |
| dense       | 1398 | 32.76      | 68.24              | 30.19           | 20.95            | 27.25 |
| random      | 1398 | 18.24      | 52.29              | 27.91           | 24.59            | 26.32 |
| none        | 1398 | 0.0        | 0.0                |                 | 22.32            | 22.32 |

### The right snippet or any snippet? (within-task)

Each task is compared with itself across the retrieval conditions, so task difficulty cancels out.

| comparison                                    | tasks   | EM diff (pts)   | 95% CI         |
|:----------------------------------------------|:--------|:----------------|:---------------|
| gold snippet in prompt vs other snippets only | 916     | +2.47           | [+1.06, +3.93] |
| other snippets only vs no context             | 916     | +2.81           | [+1.51, +4.18] |
| with gold snippet vs no context               | 1398    | +5.80           | [+4.34, +7.24] |

## Q3. Budget vs accuracy

### Main run (400 cross-file tasks; in-file cap = half the budget)

The in-file share grows with the budget here, so these columns mix 'more retrieved code' with 'more of the current file'.

| condition   | EM @1024   | EM @2048   | EM @4096   | gold in prompt % @1024   | gold in prompt % @2048   | gold in prompt % @4096   | latency s @1024   | latency s @2048   | latency s @4096   |
|:------------|:-----------|:-----------|:-----------|:-------------------------|:-------------------------|:-------------------------|:------------------|:------------------|:------------------|
| oracle      | 25.0       | 27.75      | 28.75      | 99.75                    | 99.75                    | 99.75                    | 0.47              | 0.94              | 1.76              |
| hybrid      | 23.25      | 26.75      | 28.0       | 45.5                     | 60.5                     | 76.5                     | 0.47              | 0.94              | 1.75              |
| bm25        | 24.0       | 27.0       | 27.25      | 41.75                    | 53.25                    | 69.75                    | 0.47              | 0.94              | 1.72              |
| dense       | 22.25      | 25.5       | 26.75      | 53.0                     | 66.0                     | 79.25                    | 0.47              | 0.94              | 1.75              |
| none        | 19.0       | 20.75      | 22.25      | 0.0                      | 0.0                      | 0.0                      | 0.44              | 0.54              | 0.89              |

### In-file code fixed at ≤ 512 tokens

Only the room for retrieved snippets grows with the budget, which removes the confound above.

| condition   | EM @1024   | EM @2048   | EM @4096   | gold in prompt % @1024   | gold in prompt % @2048   | gold in prompt % @4096   | latency s @1024   | latency s @2048   | latency s @4096   |
|:------------|:-----------|:-----------|:-----------|:-------------------------|:-------------------------|:-------------------------|:------------------|:------------------|:------------------|
| random      | 23.0       | 24.25      | 25.5       | 34.25                    | 54.25                    | 74.75                    | 0.06              | 0.11              | 0.19              |
| oracle      | 25.25      | 25.0       | 25.5       | 99.75                    | 99.75                    | 99.75                    | 0.06              | 0.11              | 0.18              |
| bm25        | 24.5       | 23.75      | 25.25      | 41.75                    | 57.0                     | 73.5                     | 0.06              | 0.11              | 0.18              |
| none        | 19.25      | 19.25      | 19.25      | 0.0                      | 0.0                      | 0.0                      | 0.07              | 0.07              | 0.07              |

## In-file control (main run, 100 tasks)

The next line uses only code from its own file, so retrieval should not help.

| condition   | n   | EM   | EM 95% CI    | ES    | gold in prompt %   | snippets   | prompt tokens   | EM wins/losses vs none   | ΔES vs none          | p (Holm)   |
|:------------|:----|:-----|:-------------|:------|:-------------------|:-----------|:----------------|:-------------------------|:---------------------|:-----------|
| dense       | 100 | 36.0 | [27.0, 46.0] | 64.89 | 0.0                | 3.33       | 1975            | 7/2                      | +2.76 [-1.40, +7.02] | 1.000      |
| bm25        | 100 | 35.0 | [26.0, 45.0] | 63.94 | 0.0                | 2.53       | 1976            | 5/1                      | +1.81 [-1.65, +5.26] | 1.000      |
| hybrid      | 100 | 35.0 | [26.0, 44.0] | 64.39 | 0.0                | 2.85       | 1976            | 6/2                      | +2.26 [-1.52, +6.08] | 1.000      |
| oracle      | 100 | 35.0 | [26.0, 45.0] | 63.94 | 0.0                | 2.53       | 1976            | 5/1                      | +1.81 [-1.65, +5.26] | 1.000      |
| jaccard     | 100 | 34.0 | [25.0, 44.0] | 63.9  | 0.0                | 5.63       | 1979            | 5/2                      | +1.77 [-1.75, +5.09] | 1.000      |
| random      | 100 | 33.0 | [24.0, 42.0] | 63.18 | 0.0                | 3.3        | 1976            | 3/1                      | +1.05 [-2.22, +4.01] | 1.000      |
| none        | 100 | 31.0 | [22.0, 40.0] | 62.13 | 0.0                | 0.0        | 673             |                          |                      |            |

## Data checks

- 9,800 rows for 1,400 tasks × 7 conditions; duplicates: 0; missing task–condition pairs: 0.
- Prompts over the budget: 0.
- Cross-file tasks whose gold label points outside their candidate list (a dataset error; left out of gold-based analyses): 2 (cross_file_random/3150, cross_file_random/4674).
- Different-repository control: mean cross-file tokens 1137 vs 1154 for random (median difference -13; within 25 tokens for 83% of tasks); donors from the task's own repository: 0.

## Examples

Shortest lines that fit each pattern (✓ = exact match).

### BM25 put the right snippet in the prompt and fixed the line

**cross_file_first/1653** (repository `microsoft/promptbase`; gold snippet defines `score`)

- true line: `score(mode)`
- No retrieval: `print(f"Running BigBench evaluation for mode {mode}")`
- BM25 ✓: `score(mode)`

**cross_file_first/1024** (repository `KyanChen/TTP`; gold snippet defines `show_result_pyplot`)

- true line: `show_result_pyplot(`
- No retrieval: `show_result_pyplot(model, args.img, result, args.out_file)`
- BM25 ✓: `show_result_pyplot(`

### This repository's code helped without the right snippet; other repositories' code did not

**cross_file_first/2011** (repository `Con6924/SPM`; gold snippet defines `RootConfig`)

- true line: `config: RootConfig,`
- No retrieval ✓: `config: RootConfig,`
- Other repository (control): `cfg: RootConfig,`
- Random ✓: `config: RootConfig,`

**cross_file_first/2323** (repository `KosinskiLab/pyTME`; gold snippet defines `NDArray`)

- true line: `record_type: NDArray`
- No retrieval ✓: `record_type: NDArray`
- Other repository (control): `@staticmethod`
- Random ✓: `record_type: NDArray`

### Scored wrong even with the right snippet first (exact match is strict: compare the lines)

**cross_file_random/2068** (repository `namin/llm-verified-with-monte-carlo-tree-search`; gold snippet defines `LANG`)

- true line: ````{LANG}`
- BM25: `{self.code}`
- Oracle: `{self.code}`

**cross_file_random/2784** (repository `hiroi-sora/Umi-OCR_runtime_windows`; gold snippet defines `PY3`)

- true line: `if PY3:`
- BM25: `if not os.path.exists(path):`
- Oracle: `if not os.path.exists(path):`

## Figures

![fig_retrieval](fig_retrieval.png)
![fig_generation](fig_generation.png)
![fig_gain_over_none](fig_gain_over_none.png)
![fig_retrieval_to_em](fig_retrieval_to_em.png)
![fig_budget](fig_budget.png)
![fig_gain_decomposition](fig_gain_decomposition.png)
![fig_budget_fixed_infile](fig_budget_fixed_infile.png)
