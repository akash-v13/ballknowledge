"""
ml/play_recommender.py — Play type recommender (Model 2).

Given an offensive lineup and an optional defensive lineup, recommends the
best play types to run and explains why using player-level Synergy PPP data.

Two recommendation modes:
  1. Synergy-based (no ML training required):
     Directly ranks play types by aggregated PPP across the 5 offensive
     players. Fast, interpretable, works immediately after ingestion.

  2. Model-based (requires possession_events training data):
     XGBoost classifier trained on possession outcomes. Predicts the
     probability of a successful possession for each play type.
     More accurate once enough possession data is accumulated.

Each recommendation includes a whiteboard_instructions dict — structured
player position/movement data that feeds directly into the diagram engine.
"""

import logging
import pathlib
import pickle
import sys
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from db.database import get_connection
from ml.features import FeatureStore, SYNERGY_PLAY_TYPES

logger = logging.getLogger(__name__)

MODEL_DIR = pathlib.Path(__file__).parent / "saved_models"

# ---------------------------------------------------------------------------
# Play type taxonomy — maps Synergy IDs to display names + diagram templates
# ---------------------------------------------------------------------------

PLAY_TYPE_META: dict[str, dict] = {
    "PRBallHandler": {
        "display":     "Pick & Roll (Ball Handler)",
        "diagram_key": "pick_and_roll",
        "primary_role": "G",    # preferred position for primary actor
        "secondary_role": "C",
    },
    "PRRollMan": {
        "display":     "Pick & Roll (Roll Man)",
        "diagram_key": "pick_and_roll_roll",
        "primary_role": "C",
        "secondary_role": "G",
    },
    "Isolation": {
        "display":     "Isolation",
        "diagram_key": "isolation",
        "primary_role": "G",
        "secondary_role": None,
    },
    "Spotup": {
        "display":     "Spot-Up",
        "diagram_key": "spot_up",
        "primary_role": "G",
        "secondary_role": None,
    },
    "Transition": {
        "display":     "Transition",
        "diagram_key": "transition",
        "primary_role": "G",
        "secondary_role": None,
    },
    "Postup": {
        "display":     "Post-Up",
        "diagram_key": "post_up",
        "primary_role": "C",
        "secondary_role": None,
    },
    "Handoff": {
        "display":     "Dribble Hand-Off",
        "diagram_key": "handoff",
        "primary_role": "G",
        "secondary_role": "F",
    },
    "Cut": {
        "display":     "Cut",
        "diagram_key": "cut",
        "primary_role": "F",
        "secondary_role": None,
    },
    "OffScreen": {
        "display":     "Off Screen",
        "diagram_key": "off_screen",
        "primary_role": "G",
        "secondary_role": "F",
    },
    "OffRebound": {
        "display":     "Putback",
        "diagram_key": "off_rebound",
        "primary_role": "C",
        "secondary_role": None,
    },
}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PlayerRole:
    player_id:   int
    name:        str
    position:    str
    role:        str             # primary / secondary / spacer / screener
    ppp:         float           # their PPP in this play type
    action:      str             # human-readable instruction


@dataclass
class PlayRecommendation:
    rank:                 int
    play_type:            str
    display_name:         str
    predicted_ppp:        float
    confidence:           float           # 0-1
    method:               str             # synergy / model
    player_roles:         list[PlayerRole]
    diagram_key:          str
    whiteboard_instructions: dict = field(default_factory=dict)
    explanation:          str = ""


# ---------------------------------------------------------------------------
# PlayRecommender
# ---------------------------------------------------------------------------

class PlayRecommender:
    """
    Recommends play types for a given offensive lineup.

    Usage (synergy mode — available immediately after ingestion):
        rec = PlayRecommender(season="2023-24")
        recs = rec.recommend(
            offense_ids=[2544, 201565, 203076, 1629029, 1629627],
            top_n=3,
        )
        for r in recs:
            print(r.display_name, r.predicted_ppp, r.explanation)
    """

    def __init__(
        self,
        season: str = "2023-24",
        db_path: Optional[pathlib.Path] = None,
    ):
        self.season = season
        self.db_path = db_path
        self.feature_store = FeatureStore(season=season, db_path=db_path)

        # Model-based components (populated after train())
        self._pipeline: Optional[Pipeline] = None
        self._label_encoder: Optional[LabelEncoder] = None
        self._train_meta: dict = {}

        # Synergy + player info caches
        self._synergy_cache: Optional[pd.DataFrame] = None
        self._player_cache:  Optional[pd.DataFrame] = None

    # -----------------------------------------------------------------------
    # Primary interface
    # -----------------------------------------------------------------------

    def recommend(
        self,
        offense_ids: list[int],
        defense_ids: Optional[list[int]] = None,
        top_n: int = 3,
        method: str = "synergy",   # "synergy" or "model"
    ) -> list[PlayRecommendation]:
        """
        Recommend top play types for the given lineup.

        Args:
            offense_ids:  5 offensive player IDs
            defense_ids:  5 defensive player IDs (optional, used in model mode)
            top_n:        number of recommendations to return
            method:       "synergy" uses direct PPP aggregation (default)
                          "model" uses trained classifier (requires training data)

        Returns:
            List of PlayRecommendation sorted by predicted_ppp descending
        """
        if len(offense_ids) != 5:
            raise ValueError(f"Need exactly 5 offensive players, got {len(offense_ids)}")

        if method == "model" and self._pipeline is None:
            logger.warning("Model not trained — falling back to synergy mode")
            method = "synergy"

        if method == "synergy":
            return self._recommend_synergy(offense_ids, top_n)
        else:
            return self._recommend_model(offense_ids, defense_ids, top_n)

    # -----------------------------------------------------------------------
    # Synergy-based recommendation
    # -----------------------------------------------------------------------

    def _recommend_synergy(
        self,
        offense_ids: list[int],
        top_n: int,
    ) -> list[PlayRecommendation]:
        """
        Rank play types by average PPP across the 5 players.
        Best player in each play type is assigned as primary actor.
        """
        synergy_df = self._get_synergy()
        player_df  = self._get_players()

        # Filter to offensive players
        player_synergy = synergy_df[
            synergy_df["player_id"].isin(offense_ids)
        ]

        recommendations = []
        for play_type, meta in PLAY_TYPE_META.items():
            pt_data = player_synergy[player_synergy["play_type"] == play_type]

            # Always assign roles — _assign_roles handles empty pt_data
            avg_ppp = float(pt_data["ppp"].mean()) if not pt_data.empty else 0.0
            player_rows = self._assign_roles(
                offense_ids, play_type, pt_data, player_df
            )

            explanation = self._build_explanation_synergy(
                play_type, player_rows, avg_ppp
            )
            whiteboard = self._build_whiteboard(play_type, player_rows)

            recommendations.append(PlayRecommendation(
                rank=0,               # assigned below
                play_type=play_type,
                display_name=meta["display"],
                predicted_ppp=round(avg_ppp, 3),
                confidence=min(1.0, len(pt_data) / 5),
                method="synergy",
                player_roles=player_rows,
                diagram_key=meta["diagram_key"],
                whiteboard_instructions=whiteboard,
                explanation=explanation,
            ))

        recommendations.sort(key=lambda r: r.predicted_ppp, reverse=True)
        for i, rec in enumerate(recommendations[:top_n]):
            rec.rank = i + 1

        return recommendations[:top_n]

    def _assign_roles(
        self,
        offense_ids: list[int],
        play_type: str,
        pt_data: pd.DataFrame,
        player_df: pd.DataFrame,
    ) -> list[PlayerRole]:
        """
        Assign primary / secondary / spacer roles to the 5 players
        based on their PPP for this play type.
        """
        meta = PLAY_TYPE_META[play_type]
        roles: list[PlayerRole] = []

        # Sort players by PPP descending for this play type
        pt_sorted = pt_data.sort_values("ppp", ascending=False)

        for rank, player_id in enumerate(offense_ids):
            p_row   = player_df[player_df["player_id"] == player_id]
            p_name  = p_row["full_name"].values[0] if not p_row.empty else f"Player {player_id}"
            p_pos   = p_row["position"].values[0] if not p_row.empty else "G"

            syn_row = pt_data[pt_data["player_id"] == player_id]
            ppp     = float(syn_row["ppp"].values[0]) if not syn_row.empty else 0.0

            # Role assignment: best PPP = primary, second = secondary, rest = spacer
            idx_in_sorted = list(pt_sorted["player_id"].values).index(player_id) \
                if player_id in pt_sorted["player_id"].values else rank

            if idx_in_sorted == 0:
                role   = "primary"
                action = self._primary_action(play_type, p_pos)
            elif idx_in_sorted == 1 and meta["secondary_role"] is not None:
                role   = "secondary"
                action = self._secondary_action(play_type, p_pos)
            else:
                role   = "spacer"
                action = "Space the floor"

            roles.append(PlayerRole(
                player_id=player_id,
                name=p_name,
                position=p_pos,
                role=role,
                ppp=round(ppp, 3),
                action=action,
            ))

        return roles

    def _primary_action(self, play_type: str, position: str) -> str:
        actions = {
            "PRBallHandler": "Initiate ball screen — attack the pull-up or turn the corner",
            "PRRollMan":     "Set hard screen — roll aggressively to the rim",
            "Isolation":        "Isolate your defender off the dribble — attack the closeout",
            "Spotup":           "Catch and shoot off the pass — be ready in rhythm",
            "Transition":       "Push the pace in transition — attack before defense sets",
            "Postup":           "Post up on the block — look to score or kick out",
            "Handoff":          "Initiate dribble hand-off — use your read to drive or shoot",
            "Cut":              "Cut backdoor or basket cut — read the help defender",
            "OffScreen":        "Come off the screen in rhythm — curl or fade based on coverage",
            "OffRebound":       "Crash the offensive glass — anticipate the miss",
        }
        return actions.get(play_type, "Execute the primary action")

    def _secondary_action(self, play_type: str, position: str) -> str:
        actions = {
            "PRBallHandler": "Set a hard ball screen — roll or pop based on coverage",
            "PRRollMan":     "Be the ball handler — use the screen to attack",
            "Isolation":        "Clear out — occupy your defender away from the action",
            "Spotup":           "Move to open space — be a secondary pass option",
            "Transition":       "Trail the play — be ready for kick-out or putback",
            "Postup":           "Set a high screen — be a passing option",
            "Handoff":          "Receive the hand-off — attack downhill",
            "Cut":              "Feed the cutter — read the defender and deliver",
            "OffScreen":        "Set the screen — hold your angle",
            "OffRebound":       "Box out your assignment — secure the rebound",
        }
        return actions.get(play_type, "Support the primary action")

    def _build_explanation_synergy(
        self,
        play_type: str,
        player_roles: list[PlayerRole],
        avg_ppp: float,
    ) -> str:
        if not player_roles:
            return f"No synergy data available for {play_type}."

        primary = next((p for p in player_roles if p.role == "primary"), None)
        if not primary:
            return f"Avg PPP {avg_ppp:.2f} for {PLAY_TYPE_META[play_type]['display']}."

        secondary = next((p for p in player_roles if p.role == "secondary"), None)
        sec_part  = f" with {secondary.name} ({secondary.ppp:.2f} PPP)" if secondary else ""

        return (
            f"Run {PLAY_TYPE_META[play_type]['display']} through {primary.name} "
            f"({primary.ppp:.2f} PPP){sec_part}. "
            f"Lineup average PPP: {avg_ppp:.2f}."
        )

    def _build_whiteboard(
        self,
        play_type: str,
        player_roles: list[PlayerRole],
    ) -> dict:
        """
        Build structured whiteboard data consumed by the diagram engine.
        Court coordinates are in feet (94 x 50; x=94 is the attacking baseline).
        Positions here are canonical starting positions — the diagram engine
        renders movement arrows from these.
        """
        # Canonical starting positions per role (right-side half-court)
        role_positions: dict[str, tuple[float, float]] = {
            "primary":   (62.0, 25.0),   # above the arc (its top is x=65)
            "secondary": (73.0, 32.0),   # elbow (free-throw line is x=75)
            "spacer":    (68.0,  8.0),   # wing
        }

        # Play types with no secondary player have four spacers, so there must be
        # four spots or two players are drawn on top of each other.
        spacer_positions = [
            (90.0,  3.0),   # left corner
            (90.0, 47.0),   # right corner
            (68.0,  8.0),   # left wing
            (68.0, 42.0),   # right wing
        ]
        spacer_idx = 0

        players_out = []
        for pr in player_roles:
            if pr.role == "spacer":
                pos = spacer_positions[spacer_idx % len(spacer_positions)]
                spacer_idx += 1
            else:
                pos = role_positions.get(pr.role, (70.0, 25.0))

            players_out.append({
                "player_id": pr.player_id,
                "name":      pr.name,
                "position":  pr.position,
                "role":      pr.role,
                "court_x":   pos[0],
                "court_y":   pos[1],
                "action":    pr.action,
                "ppp":       pr.ppp,
            })

        return {
            "play_type":   play_type,
            "diagram_key": PLAY_TYPE_META[play_type]["diagram_key"],
            "players":     players_out,
            "ball_start":  dict(zip(("x", "y"), role_positions["primary"])),
        }

    # -----------------------------------------------------------------------
    # Model-based recommendation (requires training data)
    # -----------------------------------------------------------------------

    def train(self) -> dict:
        """
        Train a GradientBoosting classifier on possession outcomes.
        Requires possession_events table populated with play_type labels.
        Falls back gracefully if data is insufficient.
        """
        conn = get_connection(self.db_path) if self.db_path else get_connection()
        try:
            df = pd.read_sql_query(
                """
                SELECT offense_lineup_key, play_type, points
                FROM possession_events
                WHERE offense_lineup_key IS NOT NULL
                  AND play_type IS NOT NULL
                """,
                conn,
            )
        finally:
            conn.close()

        if len(df) < 50:
            raise RuntimeError(
                f"Only {len(df)} possession_events with play_type — "
                "need at least 50. Continue ingesting game data."
            )

        # Build feature matrix
        def _key_to_ids(key: str) -> list[int]:
            return [int(x) for x in key.split("-")]

        X_rows, y_vals = [], []
        for _, row in df.iterrows():
            try:
                ids = _key_to_ids(row["offense_lineup_key"])
                if len(ids) != 5:
                    continue
                vec = self.feature_store.lineup_features(ids)
                X_rows.append(vec)
                y_vals.append(row["play_type"])
            except Exception:
                continue

        X = np.stack(X_rows)
        le = LabelEncoder()
        y  = le.fit_transform(y_vals)

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                random_state=42,
            )),
        ])

        cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")
        pipeline.fit(X, y)

        self._pipeline      = pipeline
        self._label_encoder = le
        self._train_meta = {
            "n_samples":  int(len(X_rows)),
            "n_classes":  int(len(le.classes_)),
            "cv_accuracy": round(float(cv_scores.mean()), 4),
            "classes":    list(le.classes_),
        }
        logger.info(
            "PlayRecommender trained: %d samples, CV accuracy %.3f",
            len(X_rows), cv_scores.mean(),
        )
        return self._train_meta

    def _recommend_model(
        self,
        offense_ids: list[int],
        defense_ids: Optional[list[int]],
        top_n: int,
    ) -> list[PlayRecommendation]:
        """Model-based recommendations via classifier probability scores."""
        vec = self.feature_store.lineup_features(offense_ids)
        probs = self._pipeline.predict_proba(vec.reshape(1, -1))[0]
        classes = self._label_encoder.classes_

        synergy_recs = {
            r.play_type: r
            for r in self._recommend_synergy(offense_ids, len(SYNERGY_PLAY_TYPES))
        }

        recommendations = []
        for play_type, prob in sorted(
            zip(classes, probs), key=lambda x: x[1], reverse=True
        )[:top_n]:
            syn_rec = synergy_recs.get(play_type)
            ppp     = syn_rec.predicted_ppp if syn_rec else 0.0

            meta = PLAY_TYPE_META.get(play_type, {
                "display": play_type, "diagram_key": play_type
            })
            recommendations.append(PlayRecommendation(
                rank=0,
                play_type=play_type,
                display_name=meta.get("display", play_type),
                predicted_ppp=ppp,
                confidence=round(float(prob), 3),
                method="model",
                player_roles=syn_rec.player_roles if syn_rec else [],
                diagram_key=meta.get("diagram_key", play_type),
                whiteboard_instructions=syn_rec.whiteboard_instructions if syn_rec else {},
                explanation=(
                    f"Model confidence {prob:.1%}. "
                    + (syn_rec.explanation if syn_rec else "")
                ),
            ))

        for i, rec in enumerate(recommendations):
            rec.rank = i + 1

        return recommendations

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def save(self, model_dir: pathlib.Path = MODEL_DIR) -> None:
        if self._pipeline is None:
            raise RuntimeError("No trained model to save.")
        model_dir.mkdir(parents=True, exist_ok=True)
        with open(model_dir / "play_recommender.pkl", "wb") as f:
            pickle.dump({
                "pipeline":      self._pipeline,
                "label_encoder": self._label_encoder,
                "season":        self.season,
                "train_meta":    self._train_meta,
            }, f)
        logger.info("PlayRecommender saved")

    @classmethod
    def load(
        cls,
        model_dir: pathlib.Path = MODEL_DIR,
        db_path: Optional[pathlib.Path] = None,
    ) -> "PlayRecommender":
        path = model_dir / "play_recommender.pkl"
        if not path.exists():
            raise FileNotFoundError(f"No saved model at {path}")
        with open(path, "rb") as f:
            payload = pickle.load(f)
        instance = cls(season=payload["season"], db_path=db_path)
        instance._pipeline      = payload["pipeline"]
        instance._label_encoder = payload["label_encoder"]
        instance._train_meta    = payload["train_meta"]
        return instance

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def recommendation_to_dict(self, rec: PlayRecommendation) -> dict:
        """Serialise a PlayRecommendation to a JSON-safe dict."""
        d = asdict(rec)
        return d

    def _get_synergy(self) -> pd.DataFrame:
        if self._synergy_cache is not None:
            return self._synergy_cache
        conn = get_connection(self.db_path) if self.db_path else get_connection()
        try:
            df = pd.read_sql_query(
                """
                SELECT player_id, play_type, ppp
                FROM synergy_play_types
                WHERE season = ? AND type_grouping = 'offensive'
                """,
                conn,
                params=(self.season,),
            )
        finally:
            conn.close()
        self._synergy_cache = df
        return df

    def _get_players(self) -> pd.DataFrame:
        if self._player_cache is not None:
            return self._player_cache
        conn = get_connection(self.db_path) if self.db_path else get_connection()
        try:
            df = pd.read_sql_query(
                "SELECT player_id, first_name || ' ' || last_name AS full_name, position FROM players",
                conn,
            )
        finally:
            conn.close()
        self._player_cache = df
        return df
