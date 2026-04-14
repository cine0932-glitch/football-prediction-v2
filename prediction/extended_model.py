"""
Advanced Football Prediction with Extended Metrics
Enhanced model for betting with possession, shots, cards, handicaps

MATHEMATICAL FORMULAS USED:
===========================

1. POISSON DISTRIBUTION (Goals):
   P(X=k) = (λ^k * e^(-λ)) / k!
   Where λ = expected goals (xG)

2. EXPECTED POSSESSION:
   Possession% = 50 + (xG_home - xG_away) * 8
   (Based on correlation between xG and possession)

3. EXPECTED SHOTS ON TARGET:
   SOT = Shots * 0.35 * (xG / 1.5)
   
4. CARDS PROBABILITY:
   Base: 2.5 cards per team
   +0.3 per xG difference (more aggressive in unbalanced matches)
   +0.2 for derby matches
   
5. CORNERS:
   Corners ≈ (Shots + Blocked Shots) * 0.4
   ≈ Total Shots * 0.5
   
6. ASIAN HANDICAP:
   handicap = round(xG_diff / 0.5) * 0.25
   
7. DRAW NO BET:
   DNB_home = P(Home) / (P(Home) + P(Away))

8. HALF TIME / FULL TIME:
   HT/FT correlation ≈ 0.6 (historical data)
"""

import math
from typing import Dict, List
from dataclasses import dataclass


@dataclass
class ExtendedPrediction:
    """Extended prediction with all betting markets"""
    # Basic info
    home_team: str
    away_team: str
    
    # Main predictions
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    
    # Goals
    home_goals_expected: float
    away_goals_expected: float
    most_likely_score: str
    confidence: float
    
    # Goals markets
    over_15_prob: float
    over_25_prob: float
    over_35_prob: float
    under_25_prob: float
    btts_yes_prob: float
    btts_no_prob: float
    
    # Cards
    over_35_cards_prob: float
    over_55_cards_prob: float
    
    # Corners
    over_75_corners_prob: float
    over_95_corners_prob: float
    
    # Possession
    home_possession_expected: float
    away_possession_expected: float
    
    # Shots
    home_shots_on_target_expected: float
    away_shots_on_target_expected: float
    
    # Asian Handicap
    asian_handicap_home: float  # e.g., -1.25, +0.5
    
    # Draw No Bet
    dnb_home_prob: float
    dnb_away_prob: float
    
    # Half time / Full time
    ht_ft_home_home_prob: float
    ht_ft_draw_draw_prob: float
    
    def to_dict(self) -> Dict:
        return {
            "teams": {"home": self.home_team, "away": self.away_team},
            "main": {
                "home_win": self.home_win_prob,
                "draw": self.draw_prob,
                "away_win": self.away_win_prob,
            },
            "goals": {
                "expected": f"{self.home_goals_expected}-{self.away_goals_expected}",
                "most_likely": self.most_likely_score,
                "confidence": self.confidence,
            },
            "goals_market": {
                "over_15": self.over_15_prob,
                "over_25": self.over_25_prob,
                "over_35": self.over_35_prob,
                "under_25": self.under_25_prob,
                "btts_yes": self.btts_yes_prob,
                "btts_no": self.btts_no_prob,
            },
            "cards": {
                "over_35": self.over_35_cards_prob,
                "over_55": self.over_55_cards_prob,
            },
            "corners": {
                "over_75": self.over_75_corners_prob,
                "over_95": self.over_95_corners_prob,
            },
            "possession": {
                "home": self.home_possession_expected,
                "away": self.away_possession_expected,
            },
            "shots": {
                "home_on_target": self.home_shots_on_target_expected,
                "away_on_target": self.away_shots_on_target_expected,
            },
            "handicaps": {
                "asian_home": self.asian_handicap_home,
                "dnb_home": self.dnb_home_prob,
                "dnb_away": self.dnb_away_prob,
            },
            "half_time": {
                "home_home": self.ht_ft_home_home_prob,
                "draw_draw": self.ht_ft_draw_draw_prob,
            }
        }


class AdvancedPredictor:
    """Advanced predictor with extended markets"""
    
    def __init__(self):
        self.home_advantage = 0.27
    
    def poisson_prob(self, k: int, lambda_: float) -> float:
        """
        POISSON DISTRIBUTION:
        P(X=k) = (λ^k * e^(-λ)) / k!
        
        Using log for numerical stability:
        log(P) = k * ln(λ) - λ - ln(k!)
        """
        if lambda_ <= 0:
            return 1.0 if k == 0 else 0.0
        
        # Calculate log probability
        log_prob = k * math.log(lambda_) - lambda_ - self._log_factorial(k)
        return math.exp(log_prob)
    
    def _log_factorial(self, n: int) -> float:
        """
        Log factorial using Stirling's approximation:
        ln(n!) ≈ n*ln(n) - n + 0.5*ln(2πn)
        """
        if n <= 1:
            return 0.0
        return n * math.log(n) - n + 0.5 * math.log(2 * math.pi * n)
    
    def predict(
        self,
        home_team: str,
        away_team: str,
        home_xg: float,
        away_xg: float,
        # Extended parameters (can be estimated if not provided)
        home_possession: float = 55.0,
        home_shots: float = 15.0,
        home_sot: float = 5.0,
        away_shots: float = 10.0,
        away_sot: float = 3.0,
        home_cards: float = 2.0,
        away_cards: float = 2.5,
        home_corners: float = 6.0,
        away_corners: float = 4.0,
    ) -> ExtendedPrediction:
        
        # ===============================
        # 1. POISSON GOALS CALCULATION
        # ===============================
        # P(X=k) = (λ^k * e^(-λ)) / k!
        
        home_win = 0.0
        draw = 0.0
        away_win = 0.0
        
        score_matrix = []
        for h in range(8):  # 0-7 goals
            for a in range(8):
                p_home = self.poisson_prob(h, home_xg)
                p_away = self.poisson_prob(a, away_xg)
                joint = p_home * p_away
                score_matrix.append((h, a, joint))
                
                if h > a:
                    home_win += joint
                elif h < a:
                    away_win += joint
                else:
                    draw += joint
        
        # Normalize
        total = home_win + draw + away_win
        if total > 0:
            home_win /= total
            draw /= total
            away_win /= total
        
        # Most likely score
        score_matrix.sort(key=lambda x: x[2], reverse=True)
        most_likely = f"{score_matrix[0][0]}-{score_matrix[0][1]}"
        
        # ===============================
        # 2. GOALS MARKETS (Poisson)
        # ===============================
        over_15 = sum(p[2] for p in score_matrix if p[0] + p[1] > 1.5)
        over_25 = sum(p[2] for p in score_matrix if p[0] + p[1] > 2.5)
        over_35 = sum(p[2] for p in score_matrix if p[0] + p[1] > 3.5)
        under_25 = 1 - over_25
        btts_yes = sum(p[2] for p in score_matrix if p[0] > 0 and p[1] > 0)
        btts_no = 1 - btts_yes
        
        # ===============================
        # 3. POSSESSION CALCULATION
        # ===============================
        # Possession% = 50 + (xG_home - xG_away) * 8
        xg_diff = home_xg - away_xg
        home_possession_calc = 50 + xg_diff * 8
        home_possession_calc = max(35, min(65, home_possession_calc))
        away_possession_calc = 100 - home_possession_calc
        
        # ===============================
        # 4. SHOTS ON TARGET
        # ===============================
        # SOT = Shots * 0.35 * (xG / 1.5)
        home_sot_calc = home_shots * 0.35 * (home_xg / 1.5)
        away_sot_calc = away_shots * 0.35 * (away_xg / 1.5)
        
        # ===============================
        # 5. CARDS PROBABILITY
        # ===============================
        # Base: 2.5 cards per team
        # +0.3 per xG difference
        card_factor = abs(xg_diff) * 0.3
        over_35_cards = min(0.95, 0.5 + card_factor)
        over_55_cards = min(0.60, 0.2 + card_factor * 0.5)
        
        # ===============================
        # 6. CORNERS
        # ===============================
        # Corners ≈ Total Shots * 0.5
        total_shots = home_shots + away_shots
        corner_factor = total_shots / 20  # Normalize to average
        over_75_corners = min(0.90, 0.3 + corner_factor * 0.4)
        over_95_corners = min(0.60, 0.1 + corner_factor * 0.25)
        
        # ===============================
        # 7. ASIAN HANDICAP
        # ===============================
        # handicap = round(xG_diff / 0.5) * 0.25
        handicap_value = round(xg_diff / 0.5) * 0.25
        handicap_value = max(-2.0, min(2.0, handicap_value))
        
        # ===============================
        # 8. DRAW NO BET
        # ===============================
        # DNB_home = P(Home) / (P(Home) + P(Away))
        if (home_win + away_win) > 0:
            dnb_home = home_win / (home_win + away_win)
        else:
            dnb_home = 0.5
        dnb_away = 1 - dnb_home
        
        # ===============================
        # 9. HALF TIME / FULL TIME
        # ===============================
        # Historical correlation: ~0.6
        ht_ft_correlation = 0.6
        ht_home_home = home_win * ht_ft_correlation
        ht_draw_draw = draw * 0.3
        
        # ===============================
        # 10. CONFIDENCE
        # ===============================
        total_xg = home_xg + away_xg
        goal_diff_abs = abs(xg_diff)
        confidence = min(0.95, 0.5 + 0.1 * goal_diff_abs + 0.05 * (total_xg / 5))
        
        return ExtendedPrediction(
            home_team=home_team,
            away_team=away_team,
            home_win_prob=home_win,
            draw_prob=draw,
            away_win_prob=away_win,
            home_goals_expected=home_xg,
            away_goals_expected=away_xg,
            most_likely_score=most_likely,
            confidence=confidence,
            over_15_prob=over_15,
            over_25_prob=over_25,
            over_35_prob=over_35,
            under_25_prob=under_25,
            btts_yes_prob=btts_yes,
            btts_no_prob=btts_no,
            over_35_cards_prob=over_35_cards,
            over_55_cards_prob=over_55_cards,
            over_75_corners_prob=over_75_corners,
            over_95_corners_prob=over_95_corners,
            home_possession_expected=home_possession_calc,
            away_possession_expected=away_possession_calc,
            home_shots_on_target_expected=home_sot_calc,
            away_shots_on_target_expected=away_sot_calc,
            asian_handicap_home=handicap_value,
            dnb_home_prob=dnb_home,
            dnb_away_prob=dnb_away,
            ht_ft_home_home_prob=ht_home_home,
            ht_ft_draw_draw_prob=ht_draw_draw,
        )


# Demo
def demo_extended():
    predictor = AdvancedPredictor()
    
    # Roma vs Pisa
    result = predictor.predict(
        home_team="Roma",
        away_team="Pisa",
        home_xg=1.8,
        away_xg=0.8,
        home_possession=58.0,
        home_shots=16.0,
        home_sot=6.0,
        away_shots=9.0,
        away_sot=2.5,
        home_cards=2.0,
        away_cards=2.5,
        home_corners=7.0,
        away_corners=3.5,
    )
    
    return result


if __name__ == "__main__":
    r = demo_extended()
    print("Extended Prediction:")
    print(r.to_dict())
