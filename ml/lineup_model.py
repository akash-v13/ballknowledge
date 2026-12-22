"""
ml/lineup_model.py — Lineup efficiency predictor (Model 1).

Predicts NET_RATING for a 5-man lineup using XGBoost with cross-validation.

Architecture:
  Input:  76-feature lineup vector (19 player features × 4 aggregations)
  Output: predicted NET_RATING (continuous, typically -20 to +20)
  Model:  XGBoostRegressor with early stopping

Training:
  - 5-fold cross-validation for honest evaluation
  - Hyperparameter search via RandomizedSearchCV
  - Feature importance ranking

Inference:
  - predict_lineup(player_ids) → float (predicted net rating)
  - predict_matchup(off_ids, def_ids) → float (contextualised prediction)
"""

import json
import logging
import pathlib
import pickle
import sys
from typing import Optional

import pandas as pd
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from ml.features import FeatureStore

logger = logging.getLogger(__name__)

MODEL_DIR  = pathlib.Path(__file__).parent / "saved_models"
MODEL_FILE = MODEL_DIR / "lineup_model.pkl"
META_FILE  = MODEL_DIR / "lineup_model_meta.json"


# ---------------------------------------------------------------------------
# Hyperparameter search space
# ---------------------------------------------------------------------------

XGB_PARAM_DIST = {
    "xgb__n_estimators":      [100, 200, 300, 400],
    "xgb__max_depth":         [3, 4, 5, 6],
    "xgb__learning_rate":     [0.01, 0.05, 0.1, 0.15],
    "xgb__subsample":         [0.6, 0.7, 0.8, 0.9, 1.0],
    "xgb__colsample_bytree":  [0.6, 0.7, 0.8, 0.9, 1.0],
    "xgb__min_child_weight":  [1, 3, 5],
    "xgb__reg_alpha":         [0.0, 0.1, 0.5],
    "xgb__reg_lambda":        [0.5, 1.0, 2.0],
}


# ---------------------------------------------------------------------------
# LineupModel
# ---------------------------------------------------------------------------

class LineupModel:
    """
    Trains and serves the lineup efficiency prediction model.

    Usage:
        model = LineupModel(season="2023-24")
        results = model.train()        # fits and evaluates
        model.save()

        model2 = LineupModel.load()
        rating = model2.predict_lineup([2544, 201565, 203076, 1629029, 1629627])
    """

    def __init__(
        self,
        season: Optional[str] = None,
        seasons: Optional[list[str]] = None,
        db_path: Optional[pathlib.Path] = None,
        n_iter: int = 20,
        cv_folds: int = 5,
        random_state: int = 42,
    ):
        if season is not None and seasons is not None:
            raise ValueError("provide either `season` or `seasons`, not both")
        if seasons is None:
            seasons = [season] if season is not None else ["2023-24"]

        self.seasons      = list(seasons)
        self.season       = self.seasons[-1]   # inference-default season
        self.db_path      = db_path
        self.n_iter       = n_iter
        self.cv_folds     = cv_folds
        self.random_state = random_state

        self.feature_store = FeatureStore(seasons=self.seasons, db_path=db_path)
        self.pipeline: Optional[Pipeline] = None
        self.feature_names: list[str] = []
        self.train_meta: dict = {}

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    def train(self) -> dict:
        """
        Assemble features, run hyperparameter search with cross-validation,
        refit on full dataset, and return evaluation metrics.

        Returns:
            dict with keys: mae_cv, r2_cv, mae_full, r2_full,
                            best_params, n_samples, n_features
        """
        logger.info("Assembling training data for seasons %s …", self.seasons)
        X, y, meta = self.feature_store.build_training_data()
        self.feature_names = self.feature_store.lineup_feature_names()

        n_samples, n_features = X.shape
        logger.info("Training on %d samples × %d features", n_samples, n_features)

        if n_samples < 10:
            raise RuntimeError(
                f"Only {n_samples} lineup samples — need at least 10. "
                "Ingest more data or lower min_lineup_minutes."
            )

        # Build pipeline
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("xgb",    XGBRegressor(
                objective="reg:squarederror",
                random_state=self.random_state,
                verbosity=0,
                n_jobs=1,   # the search below already uses every core; both at once is ~10x slower
            )),
        ])

        # Hyperparameter search
        # Clamp cv folds to available samples
        n_folds = min(self.cv_folds, n_samples)
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=self.random_state)

        logger.info(
            "RandomizedSearchCV: %d iterations, %d-fold CV …",
            self.n_iter, n_folds,
        )
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=XGB_PARAM_DIST,
            n_iter=self.n_iter,
            cv=cv,
            scoring="neg_mean_absolute_error",
            random_state=self.random_state,
            n_jobs=-1,
            refit=True,       # refit best model on full data
            verbose=0,
        )
        search.fit(X, y)

        self.pipeline = search.best_estimator_

        # CV metrics from search
        mae_cv = -search.best_score_

        # Full-dataset evaluation
        y_pred_full = self.pipeline.predict(X)
        mae_full    = mean_absolute_error(y, y_pred_full)
        r2_full     = r2_score(y, y_pred_full)

        # Honest CV R² via cross_val_score
        r2_scores = cross_val_score(
            self.pipeline, X, y,
            cv=cv, scoring="r2", n_jobs=-1,
        )
        r2_cv = float(r2_scores.mean())

        # Per-season counts straight from the meta DataFrame so callers can see
        # how the pooled training set was distributed.
        per_season = (
            meta.groupby("season").size().to_dict() if "season" in meta.columns else {}
        )

        self.train_meta = {
            "season":      self.season,
            "seasons":     self.seasons,
            "per_season_counts": {k: int(v) for k, v in per_season.items()},
            "n_samples":   int(n_samples),
            "n_features":  int(n_features),
            "mae_cv":      round(float(mae_cv), 4),
            "r2_cv":       round(r2_cv, 4),
            "mae_full":    round(float(mae_full), 4),
            "r2_full":     round(float(r2_full), 4),
            "best_params": {
                k: (v.item() if hasattr(v, "item") else v)
                for k, v in search.best_params_.items()
            },
        }

        logger.info(
            "Training complete — CV MAE: %.2f | CV R²: %.3f | Full MAE: %.2f",
            mae_cv, r2_cv, mae_full,
        )
        return self.train_meta

    # -----------------------------------------------------------------------
    # Inference
    # -----------------------------------------------------------------------

    def predict_lineup(self, player_ids: list[int]) -> float:
        """
        Predict NET_RATING for a 5-man offensive lineup.

        Args:
            player_ids: list of 5 NBA player IDs

        Returns:
            Predicted net rating (float, typically -20 to +20)
        """
        self._require_fitted()
        vec = self.feature_store.lineup_features(player_ids)
        return float(self.pipeline.predict(vec.reshape(1, -1))[0])

    def predict_matchup(
        self,
        offense_ids: list[int],
        defense_ids: list[int],
    ) -> float:
        """
        Predict expected NET_RATING for offense lineup vs defense lineup.
        Uses the offense-only model with defense features as context adjustments
        via separate predictions (offense_rating - defense_rating as proxy).

        For the full matchup model, use PlayRecommender which is trained on
        possession_events with both lineup keys.
        """
        self._require_fitted()
        off_rating = self.predict_lineup(offense_ids)
        # Flip roles — predict def lineup's offensive NET_RATING as a proxy
        def_rating = self.predict_lineup(defense_ids)
        # Net: how much better is offense than defense (positive = offense wins)
        return round(off_rating - def_rating, 2)

    def feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Return top_n features by XGBoost importance score."""
        self._require_fitted()
        xgb_model = self.pipeline.named_steps["xgb"]
        importances = xgb_model.feature_importances_

        df = pd.DataFrame({
            "feature":    self.feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)

        return df.head(top_n).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def save(self, model_dir: pathlib.Path = MODEL_DIR) -> None:
        """Persist the fitted pipeline and metadata to disk."""
        self._require_fitted()
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "lineup_model.pkl"
        meta_path  = model_dir / "lineup_model_meta.json"

        with open(model_path, "wb") as f:
            pickle.dump({
                "pipeline":      self.pipeline,
                "feature_names": self.feature_names,
                "season":        self.season,
                "seasons":       self.seasons,
                "train_meta":    self.train_meta,
            }, f)

        with open(meta_path, "w") as f:
            json.dump(self.train_meta, f, indent=2)

        logger.info("Model saved to %s", model_path)

    @classmethod
    def load(
        cls,
        model_dir: pathlib.Path = MODEL_DIR,
        db_path: Optional[pathlib.Path] = None,
    ) -> "LineupModel":
        """Load a previously saved model."""
        model_path = model_dir / "lineup_model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(
                f"No saved model at {model_path}. Run train() first."
            )

        with open(model_path, "rb") as f:
            payload = pickle.load(f)

        # Older pickles only saved `season`; newer ones save `seasons`.
        seasons = payload.get("seasons") or [payload["season"]]
        instance = cls(seasons=seasons, db_path=db_path)
        instance.pipeline      = payload["pipeline"]
        instance.feature_names = payload["feature_names"]
        instance.train_meta    = payload["train_meta"]
        logger.info(
            "Model loaded from %s (seasons=%s)", model_path, instance.seasons,
        )
        return instance

    def _require_fitted(self) -> None:
        if self.pipeline is None:
            raise RuntimeError("Model not fitted. Call train() or load() first.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main() -> None:
    import argparse
    import logging as _logging

    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
    )

    parser = argparse.ArgumentParser(description="Train + (optionally) save the LineupModel")
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--season",  default=None, help="Single training season (e.g. 2024-25)")
    g.add_argument(
        "--seasons", default=None,
        help="Pooled multi-season training. Comma-separated (2015-16,2016-17,...) "
             "or 'all' to use every season present in lineup_stats.",
    )
    parser.add_argument("--n-iter",  type=int, default=20,
                        help="RandomizedSearchCV iterations (default 20)")
    parser.add_argument("--cv-folds", type=int, default=5,
                        help="Cross-validation folds (default 5)")
    parser.add_argument("--no-save", action="store_true",
                        help="Train and report metrics without persisting the model")
    args = parser.parse_args()

    if args.seasons == "all":
        # Discover every season in lineup_stats so the user doesn't have to enumerate.
        from db.database import get_connection
        conn = get_connection()
        seasons = [
            row[0] for row in conn.execute(
                "SELECT DISTINCT season FROM lineup_stats ORDER BY season"
            )
        ]
        conn.close()
        if not seasons:
            print("No lineup_stats found — run ingest_analytics first.")
            return
        model = LineupModel(seasons=seasons, n_iter=args.n_iter, cv_folds=args.cv_folds)
    elif args.seasons:
        seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]
        model = LineupModel(seasons=seasons, n_iter=args.n_iter, cv_folds=args.cv_folds)
    else:
        season = args.season or "2024-25"
        model = LineupModel(season=season, n_iter=args.n_iter, cv_folds=args.cv_folds)

    meta = model.train()

    print()
    print(f"Seasons:    {', '.join(meta.get('seasons', [meta['season']]))}")
    if meta.get("per_season_counts"):
        for s, n in meta["per_season_counts"].items():
            print(f"  {s}: {n} lineups")
    print(f"Samples:    {meta['n_samples']}")
    print(f"Features:   {meta['n_features']}")
    print(f"CV  MAE:    {meta['mae_cv']}")
    print(f"CV  R^2:    {meta['r2_cv']}")
    print(f"Full MAE:   {meta['mae_full']}")
    print(f"Full R^2:   {meta['r2_full']}")

    if not args.no_save:
        model.save()
        print(f"\nSaved to:   {MODEL_FILE}")
    else:
        print("\n(skipped save — run without --no-save to persist)")


if __name__ == "__main__":
    _main()
