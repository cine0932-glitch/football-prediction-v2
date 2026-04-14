"""
Poisson Goal-Scoring Model
Predicts match scores using Poisson distribution
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import math


@dataclass
class MatchPrediction:
    """Complete match prediction result"""
    home_team: str
    away_team: str
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    home_goals_expected: float
    away_goals_expected: float
    most_likely_score: Tuple[int, int]
    over_25_prob: float
    btts_prob: float
    confidence: float
    
    def to_dict(self) -> Dict:
        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "home_win_prob": float(round(self.home_win_prob, 3)),
            "draw_prob": float(round(self.draw_prob, 3)),
            "away_win_prob": float(round(self.away_win_prob, 3)),
            "home_goals_expected": float(round(self.home_goals_expected, 2)),
            "away_goals_expected": float(round(self.away_goals_expected, 2)),
            "most_likely_score": f"{self.most_likely_score[0]}-{self.most_likely_score[1]}",
            "over_25_prob": float(round(self.over_25_prob, 3)),
            "btts_prob": float(round(self.btts_prob, 3)),
            "confidence": float(round(self.confidence, 2)),
        }


@dataclass
class ScoreProbability:
    """Probability of a specific score"""
    home_goals: int
    away_goals: int
    probability: float
    
    def to_dict(self) -> Dict:
        return {
            "score": f"{self.home_goals}-{self.away_goals}",
            "probability": float(round(self.probability, 4)),
        }


class PoissonModel:
    """Poisson distribution model for football predictions"""
    
    def __init__(
        self,
        home_advantage: float = 0.27,
        draw_correlation: float = 0.1
    ):
        self.home_advantage = home_advantage  # Goals added for home team
        self.draw_correlation = draw_correlation  # Dixon-Coles correction
    
    def calculate_expected_goals(
        self,
        home_attack: float,
        away_attack: float,
        home_defense: float,
        away_defense: float,
        is_home: bool = True,
        league_avg: float = 2.5
    ) -> Tuple[float, float]:
        """
        Calculate expected goals for both teams
        
        λ_home = home_attack * away_defense * home_advantage * league_avg
        λ_away = away_attack * home_defense * league_avg
        """
        # Home team expected goals
        home_xg = home_attack * away_defense * league_avg
        if is_home:
            home_xg *= (1 + self.home_advantage)
        
        # Away team expected goals  
        away_xg = away_attack * home_defense * league_avg
        
        return home_xg, away_xg
    
    def poisson_probability(
        self,
        k: int,
        lambda_: float
    ) -> float:
        """Calculate P(X = k) for Poisson(lambda)"""
        if lambda_ <= 0:
            return 1.0 if k == 0 else 0.0
        
        # Using log for numerical stability
        log_prob = k * np.log(lambda_) - lambda_ - self._log_factorial(k)
        return np.exp(log_prob)
    
    def _log_factorial(self, n: int) -> float:
        """Calculate log(n!) using Stirling's approximation"""
        if n <= 1:
            return 0.0
        return n * np.log(n) - n + 0.5 * np.log(2 * np.pi * n)
    
    def score_probability_matrix(
        self,
        home_xg: float,
        away_xg: float,
        max_goals: int = 6
    ) -> List[ScoreProbability]:
        """Generate full score probability matrix"""
        matrix = []
        
        for home_goals in range(max_goals + 1):
            for away_goals in range(max_goals + 1):
                home_prob = self.poisson_probability(home_goals, home_xg)
                away_prob = self.poisson_probability(away_goals, away_xg)
                
                # Assuming independence (can be improved with Dixon-Coles)
                joint_prob = home_prob * away_prob
                
                matrix.append(ScoreProbability(
                    home_goals=home_goals,
                    away_goals=away_goals,
                    probability=joint_prob
                ))
        
        # Normalize probabilities
        total = sum(sp.probability for sp in matrix)
        for sp in matrix:
            sp.probability /= total
        
        return sorted(matrix, key=lambda x: x.probability, reverse=True)
    
    def predict_outcome(
        self,
        home_xg: float,
        away_xg: float
    ) -> Dict[str, float]:
        """Calculate win/draw/lose probabilities"""
        matrix = self.score_probability_matrix(home_xg, away_xg)
        
        home_win = 0.0
        draw = 0.0
        away_win = 0.0
        
        for sp in matrix:
            if sp.home_goals > sp.away_goals:
                home_win += sp.probability
            elif sp.home_goals < sp.away_goals:
                away_win += sp.probability
            else:
                draw += sp.probability
        
        return {
            "home_win": home_win,
            "draw": draw,
            "away_win": away_win,
        }
    
    def over_under_prob(
        self,
        home_xg: float,
        away_xg: float,
        threshold: float = 2.5
    ) -> Dict[str, float]:
        """Calculate over/under probabilities"""
        matrix = self.score_probability_matrix(home_xg, away_xg)
        
        total_goals = sum(
            sp.home_goals + sp.away_goals
            for sp in matrix
        )
        avg_goals = sum(
            (sp.home_goals + sp.away_goals) * sp.probability
            for sp in matrix
        )
        
        over_prob = 0.0
        under_prob = 0.0
        
        for sp in matrix:
            if sp.home_goals + sp.away_goals > threshold:
                over_prob += sp.probability
            else:
                under_prob += sp.probability
        
        return {
            "over": over_prob,
            "under": under_prob,
            "expected": avg_goals,
        }
    
    def btts_prob(
        self,
        home_xg: float,
        away_xg: float
    ) -> float:
        """Calculate Both Teams To Score probability"""
        matrix = self.score_probability_matrix(home_xg, away_xg)
        
        btts_prob = 0.0
        for sp in matrix:
            if sp.home_goals > 0 and sp.away_goals > 0:
                btts_prob += sp.probability
        
        return btts_prob
    
    def most_likely_score(
        self,
        home_xg: float,
        away_xg: float
    ) -> Tuple[int, int]:
        """Get most likely scoreline"""
        matrix = self.score_probability_matrix(home_xg, away_xg)
        
        if matrix:
            return (matrix[0].home_goals, matrix[0].away_goals)
        return (1, 1)
    
    def confidence_score(
        self,
        home_xg: float,
        away_xg: float
    ) -> float:
        """Calculate prediction confidence (0-1)"""
        # Lower expected total goals = more randomness = lower confidence
        total_xg = home_xg + away_xg
        
        # More even matchup = more confident
        goal_diff = abs(home_xg - away_xg)
        
        # Basic confidence calculation
        confidence = min(0.95, 0.5 + 0.1 * goal_diff + 0.05 * (total_xg / 5))
        
        return confidence


class DixonColesModel:
    """Dixon-Coles model for improved predictions"""
    
    def __init__(self):
        self.rho = 0.1  # Correlation parameter
    
    def dc_probability(
        self,
        home_goals: int,
        away_goals: int,
        home_xg: float,
        away_xg: float
    ) -> float:
        """Calculate probability with Dixon-Coles correction"""
        # Get base probabilities
        pm = PoissonModel()
        home_prob = pm.poisson_probability(home_goals, home_xg)
        away_prob = pm.poisson_probability(away_goals, away_xg)
        
        base_prob = home_prob * away_prob
        
        # Apply correction for low-scoring draws
        if home_goals <= 1 and away_goals <= 1 and home_goals == away_goals:
            correction = 1 + self.rho
        else:
            correction = 1 - self.rho * (1 / (1 + home_xg) + 1 / (1 + away_xg))
        
        return base_prob * correction
    
    def predict_with_dc(
        self,
        home_xg: float,
        away_xg: float,
        max_goals: int = 6
    ) -> Dict[str, float]:
        """Full prediction with Dixon-Coles"""
        home_win = 0.0
        draw = 0.0
        away_win = 0.0
        
        for home_goals in range(max_goals + 1):
            for away_goals in range(max_goals + 1):
                prob = self.dc_probability(
                    home_goals, away_goals, home_xg, away_xg
                )
                
                if home_goals > away_goals:
                    home_win += prob
                elif home_goals < away_goals:
                    away_win += prob
                else:
                    draw += prob
        
        # Normalize
        total = home_win + draw + away_win
        return {
            "home_win": home_win / total,
            "draw": draw / total,
            "away_win": away_win / total,
        }


class MatchPredictor:
    """Main match prediction engine combining all models"""
    
    def __init__(self):
        self.poisson = PoissonModel()
        self.dixon_coles = DixonColesModel()
    
    def predict(
        self,
        home_team: str,
        away_team: str,
        home_xg: float,
        away_xg: float,
        home_strength: float = 1.0,
        away_strength: float = 1.0,
        use_dixon_coles: bool = True
    ) -> MatchPrediction:
        """Generate complete match prediction"""
        
        # Calculate expected goals with team strength
        home_xg_adj = home_xg * home_strength
        away_xg_adj = away_xg * away_strength
        
        if use_dixon_coles:
            outcome = self.dixon_coles.predict_with_dc(home_xg_adj, away_xg_adj)
            home_win = outcome["home_win"]
            draw = outcome["draw"]
            away_win = outcome["away_win"]
        else:
            outcome = self.poisson.predict_outcome(home_xg_adj, away_xg_adj)
            home_win = outcome["home_win"]
            draw = outcome["draw"]
            away_win = outcome["away_win"]
        
        # Calculate other probabilities
        over_under = self.poisson.over_under_prob(home_xg_adj, away_xg_adj)
        btts = self.poisson.btts_prob(home_xg_adj, away_xg_adj)
        most_likely = self.poisson.most_likely_score(home_xg_adj, away_xg_adj)
        confidence = self.poisson.confidence_score(home_xg_adj, away_xg_adj)
        
        return MatchPrediction(
            home_team=home_team,
            away_team=away_team,
            home_win_prob=home_win,
            draw_prob=draw,
            away_win_prob=away_win,
            home_goals_expected=home_xg_adj,
            away_goals_expected=away_xg_adj,
            most_likely_score=most_likely,
            over_25_prob=over_under["over"],
            btts_prob=btts,
            confidence=confidence,
        )
    
    def batch_predict(
        self,
        matches: List[Dict]
    ) -> List[MatchPrediction]:
        """Predict multiple matches"""
        predictions = []
        
        for match in matches:
            pred = self.predict(
                home_team=match["home_team"],
                away_team=match["away_team"],
                home_xg=match.get("home_xg", 1.4),
                away_xg=match.get("away_xg", 1.1),
                home_strength=match.get("home_strength", 1.0),
                away_strength=match.get("away_strength", 1.0),
            )
            predictions.append(pred)
        
        return predictions


class ValueBetFinder:
    """Finds value bets by comparing model to bookmaker odds"""
    
    def __init__(self, threshold: float = 0.02):
        self.threshold = threshold  # Minimum edge required
    
    def calculate_edge(
        self,
        model_prob: float,
        bookmaker_odds: float
    ) -> float:
        """Calculate betting edge"""
        implied_prob = 1 / bookmaker_odds
        return model_prob - implied_prob
    
    def is_value_bet(
        self,
        model_prob: float,
        bookmaker_odds: float
    ) -> bool:
        """Check if bet has value"""
        edge = self.calculate_edge(model_prob, bookmaker_odds)
        return bool(edge > self.threshold)
    
    def calculate_kelly_stake(
        self,
        model_prob: float,
        bookmaker_odds: float,
        bankroll: float,
        fraction: float = 0.25
    ) -> float:
        """Calculate Kelly criterion stake"""
        edge = self.calculate_edge(model_prob, bookmaker_odds)
        if edge <= 0:
            return 0
        
        # Kelly fraction
        b = bookmaker_odds - 1
        q = 1 - model_prob
        kelly = (b * model_prob - q) / b
        
        # Apply fractional Kelly
        return max(0, kelly * bankroll * fraction)
    
    def analyze_match(
        self,
        prediction: MatchPrediction,
        bookmaker_odds: Dict[str, float]
    ) -> Dict:
        """Analyze a match for value bets"""
        results = {
            "home_value": {
                "edge": float(self.calculate_edge(
                    prediction.home_win_prob,
                    bookmaker_odds.get("home", 2.0)
                )),
                "is_value": bool(self.is_value_bet(
                    prediction.home_win_prob,
                    bookmaker_odds.get("home", 2.0)
                ))
            },
            "draw_value": {
                "edge": float(self.calculate_edge(
                    prediction.draw_prob,
                    bookmaker_odds.get("draw", 3.0)
                )),
                "is_value": bool(self.is_value_bet(
                    prediction.draw_prob,
                    bookmaker_odds.get("draw", 3.0)
                ))
            },
            "away_value": {
                "edge": float(self.calculate_edge(
                    prediction.away_win_prob,
                    bookmaker_odds.get("away", 2.0)
                )),
                "is_value": bool(self.is_value_bet(
                    prediction.away_win_prob,
                    bookmaker_odds.get("away", 2.0)
                ))
            },
            "over_25_value": {
                "edge": float(self.calculate_edge(
                    prediction.over_25_prob,
                    bookmaker_odds.get("over_25", 1.9)
                )),
                "is_value": bool(self.is_value_bet(
                    prediction.over_25_prob,
                    bookmaker_odds.get("over_25", 1.9)
                ))
            },
            "btts_value": {
                "edge": float(self.calculate_edge(
                    prediction.btts_prob,
                    bookmaker_odds.get("btts", 1.8)
                )),
                "is_value": bool(self.is_value_bet(
                    prediction.btts_prob,
                    bookmaker_odds.get("btts", 1.8)
                ))
            },
        }
        
        return results
    
    def _to_native(self, obj):
        """Convert numpy types to native Python types"""
        if isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        return obj


# Demo predictions
def generate_demo_predictions() -> List[MatchPrediction]:
    """Generate sample predictions for demo"""
    predictor = MatchPredictor()
    
    matches = [
        {
            "home_team": "Manchester City",
            "away_team": "Arsenal",
            "home_xg": 2.1,
            "away_xg": 1.4,
        },
        {
            "home_team": "Liverpool",
            "away_team": "Chelsea",
            "home_xg": 1.8,
            "away_xg": 1.2,
        },
        {
            "home_team": "Manchester United",
            "away_team": "Tottenham",
            "home_xg": 1.5,
            "away_xg": 1.6,
        },
    ]
    
    return predictor.batch_predict(matches)


__all__ = [
    "PoissonModel",
    "DixonColesModel",
    "MatchPredictor",
    "ValueBetFinder",
    "MatchPrediction",
    "ScoreProbability",
]