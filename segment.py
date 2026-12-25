import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from threadpoolctl import threadpool_limits

def clip(x):
    return x.clip(x.quantile(.005), x.quantile(.995), axis=1)

def prep(df, t, g):
    x = df.iloc[:, 2:].copy()
    for c in x:
        v = x[c].astype(str).str.strip().str.replace(',', '.', regex=False)
        x[c] = pd.to_numeric(v, errors='coerce')
    print('Пропуски:', x.isna().sum().sum())
    for k in np.unique(g):
        m = g == k
        a = x.loc[m].set_axis(t[m])
        b = a.groupby(level=0).mean().interpolate('index')
        x.loc[m] = a.fillna(b.reindex(a.index)).to_numpy()
    if x.isna().any().any():
        raise ValueError('Остались пропуски')
    return x

def feat(x, t, g):
    a = clip(x)
    z = pd.DataFrame({
        'hl': a.HL,
        'blk': a.TravelingBlockPosition,
        'p': np.arcsinh(a.ManifoldPressure / 2),
        'q': np.arcsinh(a.InletFlow / 3),
        'ld': np.arcsinh(a.Load / 3),
        'bit': np.log1p(a.BitPosition.clip(lower=0)),
        'wd': a.WedgePosition.clip(0, 1),
        'rot': np.arcsinh(a.Turn_rotor.abs() / 4)
    })
    fs = []
    for k in np.unique(g):
        m = g == k
        s = t[m]
        dt = pd.to_datetime(s, unit='s')
        f = z.loc[m].set_axis(dt).rolling('30s', center=True).median()
        b = x.loc[m, ['Depth', 'BitPosition']].set_axis(s).groupby(level=0).mean()
        l = np.maximum(s - 15, s[0])
        r = np.minimum(s + 15, s[-1])
        for c, j, h in [('Depth', 'dep', .002), ('BitPosition', 'mov', .035)]:
            v = np.interp(r, b.index, b[c]) - np.interp(l, b.index, b[c])
            v = v / np.maximum(r - l, 1)
            if j == 'dep':
                v = np.maximum(v, 0)
            f[j] = np.arcsinh(v / h)
        w = x.loc[m, 'TravelingBlockPosition'].set_axis(dt).rolling('30s', center=True)
        f['rng'] = np.log1p((w.max() - w.min()) / .7)
        fs.append(f)
    f = clip(pd.concat(fs, ignore_index=True))
    wt = [.9, .4, .65, .65, .75, .8, .75, 1, 1.25, .75, .75]
    return ((f - f.mean()) / f.std()).to_numpy() * wt

def smooth(d, p=4):
    n, k = d.shape
    tr = np.empty((n, k), dtype=int)
    y = np.empty(n, dtype=int)
    ix = np.arange(k)
    v = d[0]
    for i in range(1, n):
        j = v.argmin()
        h = v[j] + p
        tr[i] = np.where(v <= h, ix, j)
        v = d[i] + np.minimum(v, h)
        v -= v.min()
    y[-1] = v.argmin()
    for i in range(n - 1, 0, -1):
        y[i - 1] = tr[i, y[i]]
    return y

def main(src, dst):
    df = pd.read_excel(src)
    if not df.ID.is_unique or df[['ID', 'Time']].isna().any().any():
        raise ValueError('Проверьте ID и Time')
    ids = df.ID.copy()
    df = df.sort_values(['Time', 'ID']).reset_index(drop=True)
    t = (df.Time - df.Time.iloc[0]).dt.total_seconds().to_numpy()
    g = np.cumsum(np.diff(t, prepend=0) > 30)
    x = prep(df, t, g)
    f = feat(x, t, g)
    km = KMeans(n_clusters=9, n_init=12, random_state=42).fit(f)
    d = km.transform(f) ** 2
    y = np.concatenate([smooth(d[g == k]) for k in np.unique(g)])
    ix = sorted(range(9), key=lambda k: -np.median(f[y == k, 8]))
    y = np.argsort(ix)[y]
    out = pd.Series(y, index=df.ID, name='class').reindex(ids).reset_index()
    if not out.ID.equals(ids) or set(out['class']) != set(range(9)):
        raise ValueError('Ошибка в итоговой таблице')
    for v in [km.labels_, y]:
        n = 1 + np.count_nonzero((np.diff(v) != 0) | (np.diff(g) != 0))
        print('Интервалы:', n)
    idx = np.random.default_rng(42).choice(len(df), 4500, replace=False)
    print('Silhouette:', silhouette_score(f[idx], y[idx]))
    print('Davies-Bouldin:', davies_bouldin_score(f, y))
    print(x.groupby(y)[['InletFlow', 'BitPosition', 'Turn_rotor']].median())
    out.to_csv(dst, index=False)

if __name__ == '__main__':
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('hakhathon_data.xlsx')
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('clusters.csv')
    if dst.resolve() == src.resolve() or dst.suffix.lower() != '.csv':
        raise ValueError('Укажите отдельный выходной файл .csv')
    with threadpool_limits(limits=1):
        main(src, dst)
