from sklearn.metrics import adjusted_rand_score
from engine import features, reference, fit, assign
import numpy as np

if __name__ == '__main__':
    x = features(reference())
    base = assign(x,fit(x)).Segment
    scores = []
    for seed in range(10):
        sample = x.sample(frac=.8,random_state=seed)
        alt = assign(x,fit(sample)).Segment
        scores.append(adjusted_rand_score(base,alt))
    print('ARI min / mean / max', min(scores),np.mean(scores),max(scores))
