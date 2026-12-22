# Hour-ahead forecasting of household appliance energy

A model can perform well on a typical hour and still miss the hours most relevant to storage scheduling. This study tests that distinction using measured energy from one low-energy home in Belgium.

![Mean absolute error in all hours and high-load hours, with separate scales](results/error.svg)

## Results

Four consecutive evaluation weeks yield 672 one-hour-ahead forecasts per method. Each high-load hour meets or exceeds the 90th percentile of that fold's training targets. This produces 62 high-load observations.

| Method | MAE (Wh) | RMSE (Wh) | High-load MAE (Wh) |
|---|---:|---:|---:|
| Previous hour | 196.5 | 368.7 | 720.3 |
| Same hour yesterday | 265.7 | 488.5 | 953.5 |
| Same hour last week | 244.2 | 457.8 | 963.9 |
| Ridge regression | 190.1 | **313.0** | **702.0** |
| Gradient-boosted trees | **158.8** | 316.9 | 807.6 |

Boosted trees reduced mean absolute error by 19.2% relative to the last observed hour, but underestimated usage on average by 69.2 Wh. Ridge regression had the lowest high-load error. The high-load subset is an evaluation slice defined after observations arrive. It cannot be used to switch models in advance.

[Hourly forecasts](results/predictions.csv) · [Weekly breakdown](results/weekly.csv) · [Aggregate scores](results/scores.csv)

## Evaluation design

1. Sum six consecutive 10-minute readings into a clock hour. Discard the trailing partial hour. There are 3,289 complete hours.
2. Use calendar variables, demand lags of 1 to 168 hours and rolling statistics shifted by one hour. Exclude contemporaneous sensor readings.
3. Start evaluation on 29 April 2016 at 18:00. Refit on expanding history at the start of each seven-day fold. Predict the next hour using only completed observations. Past observations inside the evaluation week become available as the week progresses.
4. Fit the scaler within each ridge training fold. Train boosted trees with absolute-error loss, a fixed iteration count and no random validation split. Score through 27 May 2016 at 17:00.

The target covers appliance electricity, excluding the separate lighting series. The supplied timestamps are used as recorded. Results cover one home and one season of evaluation. They do not establish generalisation to HVAC equipment, other buildings or a 24-hour forecast horizon.

## Reproduce

From this directory in a Python 3.12 virtual environment, run the following commands. The processed dataset is included for offline use.

```bash
python -m pip install -r requirements.txt
python forecast.py
python plot.py
python -m unittest -v
```

Reference environment uses NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and Matplotlib 3.10.8. To rebuild the hourly file, download the original CSV from the source below and run `python prepare.py energydata_complete.csv`. The tests check the time split, input alignment, metric definitions and absence of future information in the features.

## Data and attribution

Luis Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), UCI Machine Learning Repository. [Original data](https://github.com/LuisM78/Appliances-energy-prediction-data/blob/master/energydata_complete.csv).

The original data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included hourly series and measurement columns in the results are derived from that dataset and retain the same attribution and licence. The transformation keeps the timestamp and Appliances fields, sums Wh by hour and drops incomplete intervals.
