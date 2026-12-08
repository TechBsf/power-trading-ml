import numpy as np

from ptml.features import build_features
from ptml.models import GBM, LEAR, MLP, AsinhScaler, conformalize


def _split(df):
    X = build_features(df)
    ok = X.notna().all(axis=1)
    X, y = X[ok], df["price"][ok]
    n = int(len(X) * 0.8)
    return X.iloc[:n], y.iloc[:n], X.iloc[n:], y.iloc[n:]


def test_asinh_roundtrip_handles_negative_prices():
    y = np.array([-500.0, -10.0, 0.0, 45.0, 3000.0])
    sc = AsinhScaler().fit(y)
    assert np.allclose(sc.inverse(sc.transform(y)), y)


def test_models_beat_mean_baseline(df):
    Xtr, ytr, Xte, yte = _split(df)
    base = np.mean(np.abs(yte - ytr.mean()))
    for model in (LEAR(), GBM(n_estimators=150), MLP(epochs=8)):
        pred = model.fit(Xtr, ytr).predict(Xte)
        assert np.isfinite(pred).all()
        assert np.mean(np.abs(yte - pred)) < 0.6 * base, model.name


def test_quantiles_are_monotone_and_conformal_band_covers(df):
    Xtr, ytr, Xte, yte = _split(df)
    g = GBM(n_estimators=150).fit(Xtr.iloc[:-720], ytr.iloc[:-720])
    q = g.predict_quantiles(Xte)
    assert (np.diff(q.to_numpy(), axis=1) >= 0).all()
    qc = conformalize(q, ytr.iloc[-720:].to_numpy(), g.predict_quantiles(Xtr.iloc[-720:]))
    cov = np.mean((yte >= qc["q10"]) & (yte <= qc["q90"]))
    assert 0.7 <= cov <= 0.95
