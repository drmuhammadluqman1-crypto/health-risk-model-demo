from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from train import build_pipeline, make_synthetic_data


def test_synthetic_data_shape_and_reproducibility():
    X1, y1 = make_synthetic_data(500, seed=1)
    X2, y2 = make_synthetic_data(500, seed=1)
    assert X1.shape == (500, 5)
    assert (X1 == X2).all()
    assert (y1 == y2).all()


def test_model_beats_random_guessing():
    X, y = make_synthetic_data(2000, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = build_pipeline().fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    assert auc > 0.7
