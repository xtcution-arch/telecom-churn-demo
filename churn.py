"""Small CART-style classifier for a synthetic telecom cohort."""
import csv
import math
import random
from pathlib import Path

FEATURES = ['tenure_months','monthly_fee','month_to_month','support_calls']


def cohort(n, seed):
    rng = random.Random(seed)
    for _ in range(n):
        months = rng.randint(1,72)
        fee = rng.randint(25,110)
        flexible = rng.randint(0,1)
        calls = rng.randint(0,5)
        logit = -3.6 + 1.4*flexible + 1.3*(months<12) + .8*(fee>80) + 1.5*(calls>=4)
        yield (months,fee,flexible,calls,int(rng.random()<1/(1+math.exp(-logit))))


def impurity(rows):
    positives = sum(row[-1] for row in rows)
    return 2*positives*(len(rows)-positives)/len(rows)


def fit(rows, depth=4, min_leaf=30):
    score = impurity(rows)
    best = None
    if depth and score:
        for col in range(len(FEATURES)):
            for cut in sorted({r[col] for r in rows})[:-1]:
                left = [r for r in rows if r[col]<=cut]
                right = [r for r in rows if r[col]>cut]
                if min(len(left),len(right)) < min_leaf:
                    continue
                cost = impurity(left)+impurity(right)
                if cost < score:
                    score, best = cost, (col,cut,left,right)
    if best is None:
        return sum(r[-1] for r in rows)/len(rows)
    col,cut,left,right = best
    return (col,cut,fit(left,depth-1,min_leaf),fit(right,depth-1,min_leaf))


def predict(tree, x):
    while isinstance(tree,tuple):
        col,cut,left,right = tree
        tree = left if x[col]<=cut else right
    return tree


def main():
    tree = fit(list(cohort(2000,42)))
    test = list(cohort(500,43))
    estimates = [predict(tree,r[:-1]) for r in test]
    assert all(0<=p<=1 for p in estimates)
    assert predict(fit([(0,0,0,0,1)]), (0,0,0,0))==1
    with Path('scores.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(FEATURES+['actual_churn','risk_score'])
        w.writerows((*r,p) for r,p in zip(test,estimates))
    positives = sum(r[-1] for r in test)
    top = sorted(range(len(test)),key=estimates.__getitem__,reverse=True)[:50]
    hits = sum(test[i][-1] for i in top)
    print(f'Synthetic | {positives}/500 churned; top 50 captured {hits}; recall@10% {hits/positives:.1%}')
    print('First split:',FEATURES[tree[0]],'<=',tree[1])


if __name__ == '__main__':
    main()
