"""Hyper-parameter search of XGBoost with Optuna."""

import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from krk.data import load_data, split_data

SEED = 42
N_TRIALS = 20


def main():
    """Search the best hyper-parameters with cross-validation."""
    x_dev, _, y_dev, _ = split_data(*load_data())
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
        model = XGBClassifier(**params, random_state=SEED)
        scores = cross_val_score(
            model, x_dev, y_dev, cv=cv, scoring="average_precision"
        )
        return scores.mean()

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_TRIALS)

    print("Best PR-AUC:", study.best_value)
    print("Best parameters:", study.best_params)


if __name__ == "__main__":
    main()