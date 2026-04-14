"""
Feature Engineering Module
Calculates expected goals (xG), team strength, and form metrics
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass


@dataclass
class TeamStrength:
    """Team strength metrics"""
    attack_home: float
    attack_away: float
    defense_home: float
    defense_away: float
    overall_attack: float
    overall_defense: float
    
    def to_dict(self) -> Dict:
        return {
            "attack_home": self.attack_home,
            "attack_away": self.attack_away,
            "defense_home": self.defense_home,
            "defense_away": self.defense_away,
            "overall_attack": self.overall_attack,
            "overall_defense": self.overall_defense,
        }


@dataclass
class FormMetrics:
    """Form and momentum metrics"""
    recent_form: float  # Last 5 matches
    xg_form: float
    goals_form: float
    clean_sheet_rate: float
    failed_to_score_rate: float
    
    def to_dict(self) -> Dict:
        return {
            "recent_form": self.recent_form,
            "xg_form": self.xg_form,
            "goals_form": self.goals_form,
            "clean_sheet_rate": self.clean_sheet_rate,
            "failed_to_score_rate": self.failed_to_score_rate,
        }


class XGCalculator:
    """Calculates Expected Goals (xG) for teams and matches"""
    
    def __init__(self, decay_factor: float = 0.2):
        self.decay_factor = decay_factor
    
    def calculate_team_xg(
        self, 
        matches: pd.DataFrame, 
        team_id: int, 
        is_home: bool = True,
        n_games: int = 10
    ) -> Dict[str, float]:
        """Calculate team xG from recent matches"""
        if is_home:
            team_matches = matches[matches["home_team_id"] == team_id]
            xg_for = team_matches["xg_home"].tail(n_games)
            xg_against = team_matches["xg_away"].tail(n_games)
        else:
            team_matches = matches[matches["away_team_id"] == team_id]
            xg_for = team_matches["xg_away"].tail(n_games)
            xg_against = team_matches["xg_home"].tail(n_games)
        
        if len(xg_for) == 0:
            return {"xG_for": 1.35, "xG_against": 1.35}
        
        # Apply exponential decay weighting
        weights = self._get_decay_weights(len(xg_for))
        
        xg_for_weighted = np.average(xg_for.values, weights=weights)
        xg_against_weighted = np.average(xg_against.values, weights=weights)
        
        return {
            "xG_for": xg_for_weighted,
            "xG_against": xg_against_weighted,
        }
    
    def calculate_xg_from_shots(
        self,
        shots: pd.DataFrame,
        model: Optional[Any] = None
    ) -> np.ndarray:
        """Calculate xG from shot-level data"""
        if model is None:
            return self._calculate_xg_probabilistic(shots)
        
        features = self._extract_shot_features(shots)
        return model.predict_proba(features)[:, 1]
    
    def _calculate_xg_probabilistic(self, shots: pd.DataFrame) -> np.ndarray:
        """Classic xG calculation based on shot properties"""
        xg_values = []
        
        for _, shot in shots.iterrows():
            # Base xG from position
            distance = shot.get("distance", 20)  # meters
            angle = shot.get("angle", 0.5)  # radians
            
            # Distance factor (exponential decay with distance)
            distance_factor = np.exp(-0.08 * distance)
            
            # Angle factor (higher for central shots)
            angle_factor = 1 - (angle / np.pi) * 0.5
            
            # Shot type factor
            shot_type = shot.get("shot_type", "shot")
            type_factor = {
                "shot": 1.0,
                "header": 0.75,
                "free_play": 1.1,
                "penalty": 0.78,
            }.get(shot_type, 1.0)
            
            # Body part factor
            body_part = shot.get("body_part", "foot")
            body_factor = {
                "foot": 1.0,
                "head": 0.85,
                "other": 0.7,
            }.get(body_part, 1.0)
            
            # Big chance factor
            big_chance = shot.get("big_chance", False)
            big_chance_factor = 1.5 if big_chance else 1.0
            
            # Under pressure factor
            under_pressure = shot.get("under_pressure", False)
            pressure_factor = 0.8 if under_pressure else 1.0
            
            # Combine factors
            xg = (
                0.12 * 
                distance_factor * 
                angle_factor * 
                type_factor * 
                body_factor * 
                big_chance_factor * 
                pressure_factor
            )
            
            xg_values.append(min(xg, 0.99))  # Cap at 0.99
        
        return np.array(xg_values)
    
    def _extract_shot_features(self, shots: pd.DataFrame) -> np.ndarray:
        """Extract features for xG model"""
        features = []
        
        for _, shot in shots.iterrows():
            feature_vector = [
                shot.get("distance", 20),
                shot.get("angle", 0.5),
                1 if shot.get("shot_type") == "header" else 0,
                1 if shot.get("body_part") == "head" else 0,
                1 if shot.get("big_chance") else 0,
                1 if shot.get("under_pressure") else 0,
            ]
            features.append(feature_vector)
        
        return np.array(features)
    
    def _get_decay_weights(self, n: int) -> np.ndarray:
        """Generate exponential decay weights"""
        return np.array([(1 - self.decay_factor) ** i for i in range(n - 1, -1, -1)])
    
    def calibrate_xg(
        self, 
        predicted_xg: np.ndarray, 
        actual_goals: np.ndarray
    ) -> Tuple[float, float]:
        """Calibrate xG predictions using isotonic regression"""
        from sklearn.isotonic import IsotonicRegression
        
        # Filter for matches with actual goals
        valid_idx = ~np.isnan(actual_goals)
        pred = predicted_xg[valid_idx]
        actual = actual_goals[valid_idx]
        
        if len(pred) < 10:
            return 1.0, 0.0
        
        # Fit isotonic regression
        ir = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        ir.fit(pred, actual)
        
        return ir


class TeamStrengthCalculator:
    """Calculates team strength metrics"""
    
    def __init__(self, league_avg_goals: float = 2.5):
        self.league_avg_goals = league_avg_goals
    
    def calculate_strength(
        self,
        matches: pd.DataFrame,
        team_id: int,
        is_home: bool = True
    ) -> TeamStrength:
        """Calculate comprehensive team strength"""
        if is_home:
            team_matches = matches[matches["home_team_id"] == team_id]
            goals_for = team_matches["score_home"]
            goals_against = team_matches["score_away"]
        else:
            team_matches = matches[matches["away_team_id"] == team_id]
            goals_for = team_matches["score_away"]
            goals_against = team_matches["score_home"]
        
        if len(goals_for) == 0:
            # Default values when no history
            return TeamStrength(
                attack_home=1.0,
                attack_away=0.9,
                defense_home=1.0,
                defense_away=1.1,
                overall_attack=1.0,
                overall_defense=1.0,
            )
        
        # Calculate attack strength
        avg_goals_for = goals_for.mean()
        avg_goals_against = goals_against.mean()
        
        # Adjust for whether playing home or away
        if is_home:
            attack_strength = avg_goals_for / self.league_avg_goals
            defense_strength = self.league_avg_goals / (avg_goals_against + 0.1)
        else:
            attack_strength = avg_goals_for / (self.league_avg_goals * 0.9)
            defense_strength = self.league_avg_goals / (avg_goals_against + 0.1)
        
        # Calculate separate home/away strengths
        if is_home:
            attack_home = attack_strength
            attack_away = attack_strength * 0.9
            defense_home = defense_strength
            defense_away = defense_strength * 1.1
        else:
            attack_home = attack_strength * 1.1
            attack_away = attack_strength
            defense_home = defense_strength * 0.9
            defense_away = defense_strength
        
        return TeamStrength(
            attack_home=attack_home,
            attack_away=attack_away,
            defense_home=defense_home,
            defense_away=defense_away,
            overall_attack=attack_strength,
            overall_defense=defense_strength,
        )


class FormCalculator:
    """Calculates form and momentum metrics"""
    
    def __init__(self, decay_factor: float = 0.2):
        self.decay_factor = decay_factor
    
    def calculate_form(
        self,
        matches: pd.DataFrame,
        team_id: int,
        is_home: bool = True,
        n_games: int = 5
    ) -> FormMetrics:
        """Calculate form metrics for a team"""
        if is_home:
            team_matches = matches[matches["home_team_id"] == team_id].tail(n_games)
            goals_for = team_matches["score_home"]
            goals_against = team_matches["score_away"]
            xg_for = team_matches["xg_home"]
            xg_against = team_matches["xg_away"]
        else:
            team_matches = matches[matches["away_team_id"] == team_id].tail(n_games)
            goals_for = team_matches["score_away"]
            goals_against = team_matches["score_home"]
            xg_for = team_matches["xg_away"]
            xg_against = team_matches["xg_home"]
        
        if len(team_matches) == 0:
            return FormMetrics(
                recent_form=0.5,
                xg_form=0.5,
                goals_form=0.5,
                clean_sheet_rate=0.0,
                failed_to_score_rate=0.0,
            )
        
        # Calculate points from last n games
        points = 0
        for _, row in team_matches.iterrows():
            if is_home:
                if row["score_home"] > row["score_away"]:
                    points += 3
                elif row["score_home"] == row["score_away"]:
                    points += 1
            else:
                if row["score_away"] > row["score_home"]:
                    points += 3
                elif row["score_away"] == row["score_home"]:
                    points += 1
        
        max_points = len(team_matches) * 3
        recent_form = points / max_points if max_points > 0 else 0.5
        
        # Calculate xG form
        xg_diff = (xg_for - xg_against).mean()
        
        # Calculate goals form
        goals_diff = (goals_for - goals_against).mean() / 3  # Normalize to 0-1
        
        # Clean sheet rate
        clean_sheets = (goals_against == 0).sum()
        clean_sheet_rate = clean_sheets / len(team_matches)
        
        # Failed to score rate
        failed_to_score = (goals_for == 0).sum()
        failed_to_score_rate = failed_to_score / len(team_matches)
        
        return FormMetrics(
            recent_form=recent_form,
            xg_form=xg_diff,
            goals_form=goals_diff,
            clean_sheet_rate=clean_sheet_rate,
            failed_to_score_rate=failed_to_score_rate,
        )


class HeadToHeadAnalyzer:
    """Analyzes head-to-head records between teams"""
    
    def calculate_h2h(
        self,
        matches: pd.DataFrame,
        home_team_id: int,
        away_team_id: int,
        limit: int = 10
    ) -> Dict[str, any]:
        """Calculate head-to-head statistics"""
        # Find matches between these teams
        h2h_matches = matches[
            ((matches["home_team_id"] == home_team_id) & 
             (matches["away_team_id"] == away_team_id)) |
            ((matches["home_team_id"] == away_team_id) & 
             (matches["away_team_id"] == home_team_id))
        ].tail(limit)
        
        if len(h2h_matches) == 0:
            return {
                "home_wins": 0,
                "away_wins": 0,
                "draws": 0,
                "avg_goals": 0,
                "matches_analyzed": 0,
            }
        
        home_wins = 0
        away_wins = 0
        draws = 0
        total_goals = 0
        
        for _, row in h2h_matches.iterrows():
            # Normalize based on which team was home
            if row["home_team_id"] == home_team_id:
                if row["score_home"] > row["score_away"]:
                    home_wins += 1
                elif row["score_home"] < row["score_away"]:
                    away_wins += 1
                else:
                    draws += 1
                total_goals += row["score_home"] + row["score_away"]
            else:
                if row["score_away"] > row["score_home"]:
                    away_wins += 1
                elif row["score_away"] < row["score_home"]:
                    home_wins += 1
                else:
                    draws += 1
                total_goals += row["score_home"] + row["score_away"]
        
        return {
            "home_wins": home_wins,
            "away_wins": away_wins,
            "draws": draws,
            "avg_goals": total_goals / len(h2h_matches),
            "matches_analyzed": len(h2h_matches),
        }


__all__ = [
    "XGCalculator",
    "TeamStrengthCalculator", 
    "FormCalculator",
    "HeadToHeadAnalyzer",
    "TeamStrength",
    "FormMetrics",
]