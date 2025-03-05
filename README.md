# CIBMTR · Ranking event-free survival outcomes

[Competition](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions) · Compare risk rankings across six evaluation groups using competition data. This is a modeling exercise with no clinical validation.

## Evaluation

The 28,800 training rows split into 23,040 fitting rows and 5,760 validation rows, stratified jointly by race group and event indicator. ID, race group, ethnicity and both outcome columns are excluded from the model inputs. Other variables may still correlate with group membership.

A pair is comparable when the earlier observation is an event. At equal times an event can be compared with a censored observation. Higher risk should correspond to an earlier event and tied predictions receive half credit. The score is the mean of the six concordance indices minus their population standard deviation.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
