# Dataset

Inspect the data used in [Review Analytics](../README.md) before following the [methodology](methodology.md) or [running the analysis](usage.md).


---



## Table of Contents

- [Source](#source)
- [Fields](#fields)
- [Cohorts](#cohorts)
- [Important Notes](#important-notes)


---



## Source

The [source CSV](../data/raw/Womens%20Clothing%20E-Commerce%20Reviews.csv) was preserved byte for byte from repository commit `0ba2353`. Its filename, columns and size in rows match the public [Women’s E-Commerce Clothing Reviews dataset](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) published by nicapotato. The original checkout supplied no source manifest.

SHA-256 of the bundled copy

```text
bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0
```


---



## Fields

| Field | Meaning and handling |
|---|---|
| `Clothing ID` | Product group key. Its numeric distance has no meaning. |
| `Title`, `Review Text` | Optional text. Missing fields become empty strings. |
| `Recommended IND` | Recorded recommendation, 0 for no and 1 for yes. |
| `Rating` | Observed rating from 1 to 5 stars. |
| `Age` | Reviewer age in years. Used only in exploratory profiles. |
| `Positive Feedback Count` | Helpful vote count. Excluded from prediction because votes can arrive later. |
| `Division Name`, `Department Name`, `Class Name` | Product categories retained for descriptive analysis. |

The first unnamed CSV column is an exported row number. Each of the three category fields is missing on 14 rows. The department notebook keeps those rows in an unnamed group.


---



## Cohorts

The CSV contains 23,486 reviews of 1,206 products. Titles are missing on 3,810 rows and review bodies on 845. The analysis keeps all rows for descriptive statistics and clustering.

For prediction, 844 rows have neither title nor review body. Five more repeat a normalized text already seen. Keeping the first occurrence leaves 22,637 labeled examples across 1,177 products. No row is removed based on extreme identifiers, ages or vote counts.


---



> ## IMPORTANT NOTES
>
> The [MIT license](../LICENSE) covers the project code. The checkout contains no separate dataset license. Verify the upstream terms before redistributing or reusing the data.
