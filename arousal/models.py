"""Model factories. Scaling and SMOTE live inside an imblearn Pipeline, so they are fitted
on the training rows of each fold only."""
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def make_model(name: str, strategy: str, pos_weight: float, seed: int = 0) -> Pipeline:
    """strategy: "weight" (class weighting only) or "bsmote_<ratio>" (BorderlineSMOTE, no weights)."""
    weighted = strategy == "weight"
    steps = []
    if name == "logreg":
        steps.append(("scale", StandardScaler()))
        clf = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.05,
                                 class_weight="balanced" if weighted else None,
                                 max_iter=300, tol=1e-3, random_state=seed)
    elif name == "tree":
        clf = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50,
                                     class_weight="balanced" if weighted else None,
                                     random_state=seed)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                     class_weight="balanced_subsample" if weighted else None,
                                     n_jobs=-1, random_state=seed)
    elif name == "xgb":
        clf = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.5, tree_method="hist", eval_metric="aucpr",
                            scale_pos_weight=pos_weight if weighted else 1.0,
                            n_jobs=-1, random_state=seed)
    else:
        raise ValueError(f"unknown model {name}")

    if strategy.startswith("bsmote_"):
        ratio = float(strategy.split("_")[1])
        steps.append(("smote", BorderlineSMOTE(sampling_strategy=ratio, random_state=seed)))
    elif strategy != "weight":
        raise ValueError(f"unknown strategy {strategy}")
    return Pipeline(steps + [("clf", clf)])
