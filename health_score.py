"""
Energy Health Score
===================

A simple score (0-100) I created to summarize how "good" the energy usage is.

I made this up myself - it's not based on any industry standard.
The weights I chose are somewhat arbitrary.

Components:
- Peak usage score (25%): How well usage aligns with cheaper off-peak hours
- Waste score (25%): Based on number of anomalies detected
- Stability score (25%): How consistent the patterns are
- Efficiency score (25%): Usage compared to a baseline

Note: This is just one way to measure energy performance.
Different buildings might need different scoring systems.
"""

import numpy as np
import pandas as pd
from datetime import datetime, time
from typing import Dict, List, Tuple, Optional


class EnergyHealthScore:
    """
    Energy Health Score Calculator

    Provides a composite 0-100 score based on multiple factors
    affecting energy efficiency and cost optimization.
    """

    # Default peak hours (can be customized)
    DEFAULT_PEAK_HOURS = {
        'morning_peak': (time(8, 0), time(11, 0)),
        'evening_peak': (time(17, 0), time(21, 0))
    }

    # Benchmark consumption by facility type (kWh per hour average)
    BENCHMARKS = {
        'commercial': 150,
        'industrial': 500,
        'residential': 2.5,
        'office': 50,
        'retail': 75
    }

    def __init__(self,
                 peak_hours: Dict = None,
                 facility_type: str = 'commercial',
                 rate_per_kwh: float = 9.0):
        """
        Initialize the Health Score calculator.

        Args:
            peak_hours: Dictionary of peak period definitions
            facility_type: Type of facility for benchmarking
            rate_per_kwh: Energy cost per kilowatt-hour (in INR)
        """
        self.peak_hours = peak_hours or self.DEFAULT_PEAK_HOURS
        self.facility_type = facility_type
        self.benchmark = self.BENCHMARKS.get(facility_type, 100)
        self.rate_per_kwh = rate_per_kwh
        self.last_score_breakdown = {}

    def calculate(self,
                  consumption_data: pd.DataFrame,
                  waste_events: List[Dict] = None,
                  forecast_confidence: float = 0.85) -> Dict:
        """
        Calculate the overall Energy Health Score.

        Args:
            consumption_data: DataFrame with 'timestamp' and 'consumption' columns
            waste_events: List of detected waste events
            forecast_confidence: Model confidence (0-1)

        Returns:
            Dictionary with score and breakdown
        """
        if consumption_data.empty:
            return self._empty_result()

        # Calculate individual component scores
        peak_score = self._calculate_peak_usage_score(consumption_data)
        waste_score = self._calculate_waste_score(waste_events or [])
        stability_score = self._calculate_forecast_stability_score(forecast_confidence)
        efficiency_score = self._calculate_usage_efficiency_score(consumption_data)

        # Weighted composite score
        overall_score = (
            peak_score * 0.25 +
            waste_score * 0.25 +
            stability_score * 0.25 +
            efficiency_score * 0.25
        )

        # Round and clamp
        overall_score = max(0, min(100, round(overall_score, 1)))

        # Generate breakdown
        breakdown = {
            'overall_score': overall_score,
            'peak_usage_score': round(peak_score, 1),
            'waste_score': round(waste_score, 1),
            'forecast_stability_score': round(stability_score, 1),
            'usage_efficiency_score': round(efficiency_score, 1),
            'status': self._get_status(overall_score),
            'status_color': self._get_status_color(overall_score),
            'contributors': self._generate_contributors(
                peak_score, waste_score, stability_score, efficiency_score
            ),
            'recommendations': self._generate_recommendations(
                peak_score, waste_score, stability_score, efficiency_score
            )
        }

        self.last_score_breakdown = breakdown
        return breakdown

    def _calculate_peak_usage_score(self, df: pd.DataFrame) -> float:
        """
        Calculate score based on peak hour usage alignment.

        Higher score = more off-peak usage (better)
        """
        if df.empty or 'timestamp' not in df.columns:
            return 50.0

        df = df.copy()
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour

        # Identify peak consumption periods
        total_consumption = df['consumption'].sum()
        if total_consumption == 0:
            return 50.0

        # Calculate peak period consumption
        peak_hours = []
        for period_name, (start, end) in self.peak_hours.items():
            peak_hours.extend(range(start.hour, end.hour + 1))

        peak_consumption = df[df['hour'].isin(peak_hours)]['consumption'].sum()
        peak_percentage = peak_consumption / total_consumption

        # Score inversely proportional to peak usage
        # 0% peak = 100, 100% peak = 0
        score = 100 * (1 - peak_percentage)

        return max(0, min(100, score))

    def _calculate_waste_score(self, waste_events: List[Dict]) -> float:
        """
        Calculate score based on waste event count and severity.

        Higher score = fewer waste events (better)
        """
        if not waste_events:
            return 100.0

        # Calculate weighted waste impact
        total_impact = 0
        for event in waste_events:
            severity = event.get('severity', 'medium')
            weight = {'high': 15, 'medium': 10, 'low': 5}.get(severity, 10)
            total_impact += weight

        # Score decreases with waste impact
        score = 100 - min(total_impact, 100)

        return max(0, score)

    def _calculate_forecast_stability_score(self, confidence: float) -> float:
        """
        Calculate score based on forecast confidence/stability.

        Higher score = more stable predictions (better)
        """
        # Convert confidence (0-1) to score (0-100)
        score = confidence * 100
        return max(0, min(100, score))

    def _calculate_usage_efficiency_score(self, df: pd.DataFrame) -> float:
        """
        Calculate score based on consumption vs benchmark.

        Higher score = more efficient usage (better)
        """
        if df.empty:
            return 50.0

        avg_consumption = df['consumption'].mean()

        if self.benchmark == 0:
            return 50.0

        # Score based on how much below benchmark
        efficiency_ratio = self.benchmark / max(avg_consumption, 0.1)

        # Scale to 0-100
        score = min(efficiency_ratio, 1.5) * 66.67  # 150% efficiency = 100 score

        return max(0, min(100, score))

    def _get_status(self, score: float) -> str:
        """Get status label for score."""
        if score >= 90:
            return "Excellent"
        elif score >= 80:
            return "Good"
        elif score >= 70:
            return "Fair"
        elif score >= 60:
            return "Poor"
        else:
            return "Critical"

    def _get_status_color(self, score: float) -> str:
        """Get color code for score visualization."""
        if score >= 80:
            return "#00A884"  # Green
        elif score >= 60:
            return "#FF9500"  # Orange
        else:
            return "#FF3B30"  # Red

    def _generate_contributors(self, peak: float, waste: float,
                                stability: float, efficiency: float) -> List[Dict]:
        """Generate contributor breakdown for visualization."""
        return [
            {
                'name': 'Peak Usage',
                'score': round(peak, 1),
                'weight': 25,
                'impact': 'positive' if peak >= 70 else 'negative',
                'description': 'Measures how well consumption aligns with off-peak periods'
            },
            {
                'name': 'Waste Events',
                'score': round(waste, 1),
                'weight': 25,
                'impact': 'positive' if waste >= 70 else 'negative',
                'description': 'Measures absence of energy waste patterns'
            },
            {
                'name': 'Forecast Stability',
                'score': round(stability, 1),
                'weight': 25,
                'impact': 'positive' if stability >= 70 else 'negative',
                'description': 'Measures confidence in consumption predictions'
            },
            {
                'name': 'Usage Efficiency',
                'score': round(efficiency, 1),
                'weight': 25,
                'impact': 'positive' if efficiency >= 70 else 'negative',
                'description': 'Measures consumption relative to benchmarks'
            }
        ]

    def _generate_recommendations(self, peak: float, waste: float,
                                   stability: float, efficiency: float) -> List[Dict]:
        """Generate actionable recommendations based on scores."""
        recommendations = []

        if peak < 70:
            recommendations.append({
                'priority': 'high',
                'area': 'Peak Usage',
                'action': 'Shift non-essential operations to off-peak hours',
                'impact': 'Potential 10-15% cost reduction',
                'effort': 'Medium'
            })

        if waste < 70:
            recommendations.append({
                'priority': 'high',
                'area': 'Waste Reduction',
                'action': 'Review and address detected waste events',
                'impact': 'Immediate cost savings',
                'effort': 'Low'
            })

        if stability < 70:
            recommendations.append({
                'priority': 'medium',
                'area': 'Data Quality',
                'action': 'Improve data collection for better forecasts',
                'impact': 'More accurate planning',
                'effort': 'Medium'
            })

        if efficiency < 70:
            recommendations.append({
                'priority': 'medium',
                'area': 'Efficiency',
                'action': 'Audit equipment and processes for efficiency gains',
                'impact': 'Long-term cost reduction',
                'effort': 'High'
            })

        return recommendations

    def _empty_result(self) -> Dict:
        """Return empty result when no data available."""
        return {
            'overall_score': 0,
            'peak_usage_score': 0,
            'waste_score': 0,
            'forecast_stability_score': 0,
            'usage_efficiency_score': 0,
            'status': 'No Data',
            'status_color': '#6B7280',
            'contributors': [],
            'recommendations': []
        }

    def get_trend(self, historical_scores: List[float]) -> Dict:
        """
        Analyze trend in health scores over time.

        Args:
            historical_scores: List of previous scores

        Returns:
            Trend analysis dictionary
        """
        if len(historical_scores) < 2:
            return {'trend': 'stable', 'change': 0}

        recent_avg = np.mean(historical_scores[-3:]) if len(historical_scores) >= 3 else historical_scores[-1]
        previous_avg = np.mean(historical_scores[:-3]) if len(historical_scores) > 3 else historical_scores[0]

        change = recent_avg - previous_avg

        if change > 5:
            trend = 'improving'
        elif change < -5:
            trend = 'declining'
        else:
            trend = 'stable'

        return {
            'trend': trend,
            'change': round(change, 1),
            'recent_average': round(recent_avg, 1),
            'previous_average': round(previous_avg, 1)
        }
