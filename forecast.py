"""Rolling one-hour-ahead appliance energy forecasts, with weekly retraining."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
WEEK = 7 * 24
N_FOLDS = 4
MODELS = ['last_hour', 'yesterday', 'last_week', 'ridge', 'boosting']

def load():
    y = pd.read_csv(ROOT/'hourly.csv', index_col='date', parse_dates=True)['Wh']
    if y.isna().any() or not y.index.equals(pd.date_range(y.index[0], periods=len(y), freq='h')):
        raise ValueError('Expected consecutive hourly measurements')
    return y

def features(y):
    """Row t uses calendar information and measurements strictly earlier than t."""
    x = pd.DataFrame(index=y.index)
    for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
        x[f'lag_{lag}'] = y.shift(lag)
    for window in [3, 12, 24, 168]:
        past = y.shift(1).rolling(window)
        x[f'mean_{window}'] = past.mean()
        x[f'std_{window}'] = past.std()
    for period, values in [(24, y.index.hour), (7, y.index.dayofweek)]:
        x[f'sin_{period}'] = np.sin(2*np.pi*values/period)
        x[f'cos_{period}'] = np.cos(2*np.pi*values/period)
    x['weekend'] = (y.index.dayofweek >= 5).astype(int)
    return x.dropna()

def evaluate(y, n_folds=N_FOLDS):
    x = features(y)
    if n_folds < 1 or len(x) < (n_folds+2)*WEEK:
        raise ValueError('Need at least two training weeks after lag creation')
    parts = []
    for fold in range(n_folds):
        cut = len(x)-(n_folds-fold)*WEEK
        train, test = x.iloc[:cut], x.iloc[cut:cut+WEEK]
        actual = y.loc[train.index]
        frame = pd.DataFrame({'actual': y.loc[test.index], 'fold': fold+1,
                              'last_hour': test.lag_1, 'yesterday': test.lag_24,
                              'last_week': test.lag_168})
        models = {
            'ridge': make_pipeline(StandardScaler(), Ridge(alpha=20.0)),
            'boosting': HistGradientBoostingRegressor(
                loss='absolute_error', max_iter=90, max_leaf_nodes=9,
                learning_rate=.06, min_samples_leaf=25,
                l2_regularization=1.0, early_stopping=False, random_state=37)
        }
        for name, model in models.items():
            model.fit(train,actual)
            frame[name] = np.maximum(0,model.predict(test))
        # Define unusually high demand from past data only.
        frame['high_load'] = frame.actual >= actual.quantile(.90)
        parts.append(frame)
    return pd.concat(parts)

def scores(df):
    errors = df[MODELS].subtract(df.actual,axis=0)
    return pd.DataFrame({'MAE_Wh': errors.abs().mean(),
                         'RMSE_Wh': np.sqrt(errors.pow(2).mean()),
                         'high_load_MAE_Wh': errors[df.high_load].abs().mean(),
                         'bias_Wh': errors.mean()})

def main():
    y = load()
    df = evaluate(y)
    by_week = pd.concat({i:scores(part) for i,part in df.groupby('fold')},
                        names=['week','model'])
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    scores(df).to_csv(out/'scores.csv',float_format='%.4f',index_label='model')
    by_week.to_csv(out/'weekly.csv',float_format='%.4f')
    df.to_csv(out/'predictions.csv',float_format='%.4f')
    print(len(y), 'complete hours, test from', df.index.min(), 'to', df.index.max())
    print(scores(df).round(2))
    print(by_week.MAE_Wh.unstack().round(1))

if __name__ == '__main__':
    main()
