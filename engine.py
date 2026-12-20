from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from threadpoolctl import threadpool_limits
import joblib

ROOT = Path(__file__).parent
FIELDS = ['Recency','Frequency','Spending','Deals','Visits']
AMOUNTS = ['Mnt'+s for s in ['Wines','Fruits','MeatProducts','FishProducts','SweetProducts','GoldProds']]
CHANNELS = ['NumWebPurchases','NumStorePurchases','NumCatalogPurchases']

def features(df):
    if df.empty:
        raise ValueError('Provide at least one customer.')
    if set(FIELDS) <= set(df):
        x = df[FIELDS].copy()
    else:
        cols = AMOUNTS + CHANNELS + ['Recency','NumDealsPurchases','NumWebVisitsMonth']
        if not set(cols) <= set(df):
            raise ValueError('Use the template or the original SmartCart CSV.')
        a = df[cols].apply(pd.to_numeric, errors='coerce')
        validate(a)
        x = pd.DataFrame(dict(Recency=a.Recency, Frequency=a[CHANNELS].sum(axis=1),
                              Spending=a[AMOUNTS].sum(axis=1), Deals=a.NumDealsPurchases,
                              Visits=a.NumWebVisitsMonth))
    x = x.apply(pd.to_numeric, errors='coerce')
    validate(x)
    return x

def validate(x):
    if not np.isfinite(x.to_numpy()).all() or (x < 0).any().any():
        raise ValueError('All behavior fields require finite, nonnegative numbers.')

def reference():
    return pd.read_csv(ROOT/'smartcart_customers.csv')

def compare(x):
    rows = []
    for mode in ['Full','PCA 90%','PCA 95%']:
        steps = [StandardScaler()]
        if mode != 'Full':
            steps.append(PCA(n_components=int(mode[4:6])/100, svd_solver='full'))
        z = make_pipeline(*steps).fit_transform(x)
        for k in range(2,7):
            for name, alg in [('KMeans',KMeans(k,n_init=20,random_state=42)),
                              ('Ward',AgglomerativeClustering(k)),
                              ('GMM',GaussianMixture(k,n_init=3,random_state=42))]:
                y = alg.fit_predict(z)
                rows.append([mode,z.shape[1],name,k,silhouette_score(z,y),
                             davies_bouldin_score(z,y),calinski_harabasz_score(z,y),
                             np.bincount(y).min()])
    return pd.DataFrame(rows,columns=['Space','Dimensions','Model','K','Silhouette','DB','CH','Smallest'])

ACTIONS = {
    'Light shoppers':'Test a small starter bundle against the standard offer.',
    'Deal buyers':'Test a limited coupon and compare profit after discounts.',
    'High spenders':'Test early access to new items without a blanket discount.'
}

def fit(data):
    x = features(data)
    model = make_pipeline(StandardScaler(), PCA(n_components=.95,svd_solver='full'),
                          KMeans(3,n_init=20,random_state=42))
    with threadpool_limits(1):
        labels = model.fit_predict(x)
    order = x.groupby(labels).Spending.mean().sort_values().index
    names = dict(zip(order,ACTIONS))
    return model,names,x.min(),x.max()

def assign(data,bundle):
    model,names,low,high = bundle
    x = features(data)
    with threadpool_limits(1):
        x['Outside range'] = ((x < low) | (x > high)).any(axis=1)
        x['Segment'] = [names[i] for i in model.predict(x[FIELDS])]
    x['Experiment'] = x.Segment.map(ACTIONS)
    x.loc[x['Outside range'],'Experiment'] = 'Review unusual values before acting.'
    return x

def build(data):
    bundle = fit(data)
    out = assign(data,bundle)
    out['Response'] = data.Response
    g = out.groupby('Segment')
    summary = g[FIELDS+['Response']].mean()
    summary['Customers'] = g.size()
    summary['Total'] = g.Spending.sum()
    summary.to_csv(ROOT/'segments.csv')
    joblib.dump(bundle,ROOT/'pipeline.joblib')
    print(summary.to_string(), bundle[0][1].explained_variance_ratio_.sum())

if __name__ == '__main__':
    data = reference()
    with threadpool_limits(1):
        compare(features(data)).to_csv(ROOT/'comparison.csv',index=False)
        build(data)
