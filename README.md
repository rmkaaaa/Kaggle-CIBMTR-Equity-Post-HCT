# CIBMTR · Ranking event-free survival outcomes

[Competition](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions) · Compare risk rankings across six evaluation groups using competition data. This is a modeling exercise with no clinical validation.

## Evaluation

The 28,800 training rows split into 23,040 fitting rows and 5,760 validation rows, stratified jointly by race group and event indicator. ID, race group, ethnicity and both outcome columns are excluded from the model inputs. Other variables may still correlate with group membership.

A pair is comparable when the earlier observation is an event. At equal times an event can be compared with a censored observation. Higher risk should correspond to an earlier event and tied predictions receive half credit. The score is the mean of the six concordance indices minus their population standard deviation.

## Local validation

| Method | Mean C | Group SD | Score |
|---|---:|---:|---:|
| Constant | .5000 | .0000 | .5000 |
| Age | .5812 | .0149 | .5663 |
| Event indicator | .6561 | .0183 | .6378 |
| Negative cumulative hazard | .6802 | .0132 | .6670 |
| Wider trees | .6827 | .0152 | .6675 |
| Rank blend | .6829 | .0144 | **.6685** |

The Nelson–Aalen curve is estimated on fitting rows only. Its negative value at each follow-up time serves as a proxy target. Censored observations still have unknown event times. Equal-weight percentile ranks combine two hazard fits and the event model. Ranks are batch-relative and cannot be interpreted as survival probabilities.

[Group concordance](groups.csv) ranges from .6706 to .7122 for the blend. The [aggregate scores](scores.csv) come from a single split used for selection. The narrow advantage over wider trees needs replication.

**Итог.** Средний ранг трёх моделей дал лучший результат на отложенной части. Открытый тест содержит три строки и проверяет только формат файла. Сравнение групп не доказывает справедливость модели.

## Reproduce

Place train.csv, test.csv, data_dictionary.csv, sample_submission.csv under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
