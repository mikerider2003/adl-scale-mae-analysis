"""Regularized multinomial probes on frozen features."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm


# Choose regularization on tuning data, then refit the probe on all training data.
def fit_probe(features, labels, fitting, tuning):
    best_score, best_c = -1, None
    # Keep the original inverse-strength grid; sklearn now accepts alpha=1/C.
    candidates = (0.001, 0.01, 0.1, 1, 10, 100)

    with tqdm(
        total=len(candidates) + 1, desc="Fitting probe", position=2, leave=False
    ) as progress:
        # Fit scaling on the fitting subset and compare candidates using tuning macro-F1.
        for c in candidates:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(alpha=1.0 / c, solver="lbfgs", max_iter=2000),
            )
            model.fit(features[fitting], labels[fitting])
            score = f1_score(
                labels[tuning], model.predict(features[tuning]), average="macro"
            )
            if score > best_score:
                best_score, best_c = score, c
            progress.set_postfix(C=c, best_f1=f"{best_score:.4f}")
            progress.update(1)

        # Train the selected pipeline again using the complete training set.
        progress.set_description("Refitting best probe")
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=1.0 / best_c, solver="lbfgs", max_iter=2000),
        )
        model.fit(features, labels)
        progress.update(1)

    return model, best_c, best_score
