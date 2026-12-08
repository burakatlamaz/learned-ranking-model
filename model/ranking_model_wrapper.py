from typing import List
import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler, minmax_scale
from matplotlib import pyplot as plt

RANDOM_PLAN_SAMPLING_SIZE = 30  # number of random opponents to compare against in inference


# Leaderboard try on
class RankingModelWrapper:
    def __init__(self):
        # Model and learned parameters
        self.model = xgb.XGBRegressor()
        self.scaler = StandardScaler()

        # Hyperparameter search ranges for Optuna (min, max)
        self.optuna_params = {
            'objective':        'reg:squarederror',
            'tree_method':      'hist',
            'learning_rate':    (0.01, 0.3),
            'max_depth':        (3, 7),
            'n_estimators':     (100, 600),
            'subsample':        (0.6, 1.0),
            'colsample_bytree': (0.4, 1.0),
            'min_child_weight': (1, 10),
            'gamma':            (0.0, 3.0),
            'reg_lambda':       (0.1, 5.0),
            'random_state':     42,
            'n_jobs':           -1,
        }
        self.cv_factor = 5

    def fit(self, train_sql: np.ndarray, train_features: np.ndarray, train_labels: np.ndarray):
        def build_pairs(features_scaled, labels_log, groups):
            pair_x, pair_y = [], []
            group_indices = {}

            for i, group in enumerate(groups):
                if group not in group_indices:
                    group_indices[group] = []
                group_indices[group].append(i)

            for indices in group_indices.values():
                if len(indices) < 2:
                    continue

                for i in range(len(indices)):
                    for j in range(i + 1, len(indices)):
                        idx1 = indices[i]
                        idx2 = indices[j]

                        diff = features_scaled[idx1] - features_scaled[idx2]
                        label_diff = labels_log[idx1] - labels_log[idx2]

                        pair_x.append(diff)
                        pair_y.append(label_diff)

                        pair_x.append(-diff)
                        pair_y.append(-label_diff)

            if len(pair_x) > 210000:
                random = np.random.RandomState(self.optuna_params['random_state'])
                chosen = random.choice(len(pair_x), 210000, replace=False)
                pair_x = [pair_x[i] for i in chosen]
                pair_y = [pair_y[i] for i in chosen]

            return np.array(pair_x), np.array(pair_y)

        # --- Optuna objective: KFold CV to evaluate a hyperparameter set ---
        def objective(trial):
            params = {
                'objective': self.optuna_params["objective"],
                'tree_method': self.optuna_params["tree_method"],
                'learning_rate': trial.suggest_float("learning_rate", *self.optuna_params['learning_rate'], log=True),
                'max_depth': trial.suggest_int("max_depth", *self.optuna_params['max_depth']),
                'n_estimators': trial.suggest_int("n_estimators", *self.optuna_params['n_estimators']),
                'subsample': trial.suggest_float("subsample", *self.optuna_params['subsample']),
                'colsample_bytree': trial.suggest_float("colsample_bytree", *self.optuna_params['colsample_bytree']),
                'min_child_weight': trial.suggest_int("min_child_weight", *self.optuna_params['min_child_weight']),
                'gamma': trial.suggest_float("gamma", *self.optuna_params['gamma']),
                'reg_lambda': trial.suggest_float("reg_lambda", *self.optuna_params['reg_lambda'], log=True),
                'random_state': self.optuna_params['random_state'],
                'n_jobs': self.optuna_params['n_jobs']
            }

            scaler = StandardScaler()

            x_train = scaler.fit_transform(features[train_idx])
            y_train = labels_log[train_idx]
            sql_train = train_sql[train_idx]

            x_val = scaler.transform(features[val_idx])
            y_val = labels_log[val_idx]
            sql_val = train_sql[val_idx]

            pair_x_train, pair_y_train = build_pairs(x_train, y_train, sql_train)
            pair_x_val, pair_y_val = build_pairs(x_val, y_val, sql_val)

            if len(pair_x_train) == 0 or len(pair_x_val) == 0:
                return float("inf")

            model = xgb.XGBRegressor(**params)
            model.fit(pair_x_train, pair_y_train)

            pred = model.predict(pair_x_val)
            return mean_absolute_error(pair_y_val, pred)
            

        # Prepare data
        features = np.array(train_features, dtype=float)
        labels = np.array(train_labels, dtype=float)
        labels_log = np.log1p(labels)

        rng = np.random.RandomState(self.optuna_params["random_state"])
        multi_idx = np.array([i for i, sql in enumerate(train_sql) if np.sum(train_sql == sql) >= 2])

        rng.shuffle(multi_idx)
        split = int(0.8 * len(multi_idx))

        train_idx = multi_idx[:split]
        val_idx = multi_idx[split:]

        n_groups = 0
        for g in np.unique(train_sql):
            if np.sum(train_sql == g) >= 2:
                n_groups += 1
        print(f"Training queries with multiple plans: {n_groups}")

        # Run Optuna hyperparameter search
        sampler = optuna.samplers.TPESampler(seed=self.optuna_params['random_state'])
        study = optuna.create_study(direction="minimize", sampler=sampler)

        study.optimize(objective, n_trials=50, show_progress_bar=False)

        # Graph for ReadMe
        trial_values = []
        for trial in study.trials:
            if trial.value is not None and np.isfinite(trial.value):
                trial_values.append(trial.value)

        plt.figure(figsize=(8, 4))
        plt.plot(range(len(trial_values)), trial_values, marker='o')
        plt.xlabel("Optuna trial")
        plt.ylabel("Validation MAE")
        plt.title("Optuna optimization history")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("optuna_history.png", dpi=200)
        plt.close()

        best_params = study.best_trial.params
        print(f"Best params: {best_params}")

        # Final training on all available training data
        self.scaler.fit(features)
        features_scaled = self.scaler.transform(features)
        pair_x, pair_y = build_pairs(features_scaled, labels_log, train_sql)
        print(f"Final pairwise training samples: {len(pair_x)}")


        # Train final model with best hyperparameters
        self.model = xgb.XGBRegressor(
            objective=self.optuna_params["objective"],
            tree_method=self.optuna_params["tree_method"],
            random_state=self.optuna_params["random_state"],
            n_jobs=self.optuna_params["n_jobs"],
            **best_params
        )
        self.model.fit(pair_x, pair_y)



    def inference(self, sql: str, plan_candidates_features: List[List[float]]) -> int:
        data = np.array(plan_candidates_features, dtype=float)
        plan_count = len(data)

        if plan_count == 1:
            return 0
        
        data_scaled = self.scaler.transform(data)

        # Second score: compare each plan to a few other plans
        rng = np.random.RandomState(0)
        sample_size = min(plan_count - 1, RANDOM_PLAN_SAMPLING_SIZE)
        model_scores = np.zeros(plan_count)

        for i in range(plan_count):
            other_indices = []
            for j in range(plan_count):
                if i != j:
                    other_indices.append(j)

            sampled_indices = rng.choice(other_indices, size=sample_size, replace=False)
            diffs = data_scaled[i] - data_scaled[sampled_indices]
            predictions = self.model.predict(diffs)
            model_scores[i] = np.mean(predictions)

        model_scores = minmax_scale(model_scores)

        return int(np.argmin(model_scores))
