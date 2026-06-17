"""
Summary Generator
=================

Generates text summaries from the analysis results.

This takes the numbers from other modules and turns them into
readable sentences. It's mostly string formatting.

Example: "Analysis of 1000 records shows total consumption of 50000 kWh"
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class InsightType(Enum):
    """Types of business insights."""
    PATTERN = "pattern"
    ANOMALY = "anomaly"
    TREND = "trend"
    OPPORTUNITY = "opportunity"
    RISK = "risk"
    RECOMMENDATION = "recommendation"


class Priority(Enum):
    """Insight priority levels."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class Insight:
    """Represents a business insight."""
    insight_type: InsightType
    priority: Priority
    title: str
    description: str
    metric: float
    metric_unit: str
    impact: str
    recommendation: str
    confidence: float


class InsightsEngine:
    """
    Business Intelligence Engine for Energy Analytics

    Generates actionable insights from consumption patterns,
    forecasts, and waste detection results.
    """

    # Insight templates
    PATTERN_TEMPLATES = {
        'peak_hour_pattern': {
            'template': "Peak consumption consistently occurs between {peak_hours} with average {peak_avg:.1f} kWh",
            'recommendation': "Consider shifting non-essential operations to off-peak hours",
            'impact_type': 'cost_reduction'
        },
        'weekend_pattern': {
            'template': "Weekend consumption is {weekend_ratio:.1f}% {direction} weekday averages",
            'recommendation': "Review weekend equipment schedules for optimization opportunities",
            'impact_type': 'cost_reduction'
        },
        'seasonal_pattern': {
            'template': "Consumption increased by {change:.1f}% in {season} months",
            'recommendation': "Prepare HVAC systems for seasonal demand changes",
            'impact_type': 'planning'
        },
        'morning_ramp': {
            'template': "Consumption rises sharply between {start_hour}:00 and {end_hour}:00",
            'recommendation': "Stagger equipment startup to reduce peak demand charges",
            'impact_type': 'peak_management'
        }
    }

    def __init__(self, rate_per_kwh: float = 9.0):
        """
        Initialize the Insights Engine.

        Args:
            rate_per_kwh: Energy cost per kWh for calculations (in INR)
        """
        self.rate_per_kwh = rate_per_kwh
        self.generated_insights: List[Insight] = []

    def generate_insights(self,
                          consumption_data: pd.DataFrame,
                          waste_analysis: Dict = None,
                          cost_analysis: Dict = None,
                          health_score: Dict = None,
                          forecast: List[float] = None) -> Dict:
        """
        Generate comprehensive business insights.

        Args:
            consumption_data: DataFrame with 'timestamp' and 'consumption'
            waste_analysis: Results from WasteDetector
            cost_analysis: Results from CostOptimizer
            health_score: Results from EnergyHealthScore
            forecast: Future consumption predictions

        Returns:
            Comprehensive insights dictionary
        """
        if consumption_data.empty:
            return self._empty_result()

        insights = []

        # Generate different types of insights
        insights.extend(self._analyze_consumption_patterns(consumption_data))
        insights.extend(self._analyze_trends(consumption_data))

        if waste_analysis:
            insights.extend(self._analyze_waste_impact(waste_analysis))

        if cost_analysis:
            insights.extend(self._analyze_cost_opportunities(cost_analysis))

        if health_score:
            insights.extend(self._analyze_health_score(health_score))

        if forecast:
            insights.extend(self._analyze_forecast(forecast, consumption_data))

        # Sort by priority
        priority_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
        insights.sort(key=lambda x: priority_order.get(x.priority.value, 3))

        # Store generated insights
        self.generated_insights = insights

        # Generate summary
        summary = self._generate_executive_summary(insights, consumption_data)

        return {
            'total_insights': len(insights),
            'insights': [self._insight_to_dict(i) for i in insights],
            'summary': summary,
            'by_priority': self._group_by_priority(insights),
            'by_type': self._group_by_type(insights),
            'key_metrics': self._extract_key_metrics(consumption_data, waste_analysis, cost_analysis),
            'action_items': self._generate_action_items(insights)
        }

    def _analyze_consumption_patterns(self, df: pd.DataFrame) -> List[Insight]:
        """Analyze consumption patterns and generate insights."""
        insights = []

        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6])

        # Peak hour analysis
        hourly_avg = df.groupby('hour')['consumption'].mean()
        peak_hour = hourly_avg.idxmax()
        peak_avg = hourly_avg.max()

        insights.append(Insight(
            insight_type=InsightType.PATTERN,
            priority=Priority.HIGH,
            title="Peak Consumption Pattern Identified",
            description=f"Peak consumption consistently occurs at {peak_hour}:00 with average {peak_avg:.1f} kWh",
            metric=peak_avg,
            metric_unit="kWh",
            impact=f"Shifting operations could save ₹{peak_avg * self.rate_per_kwh * 30 * 0.15:.2f}/month",
            recommendation="Consider shifting non-essential operations to off-peak hours (before 8 AM or after 10 PM)",
            confidence=0.85
        ))

        # Weekend vs weekday analysis
        weekday_avg = df[~df['is_weekend']]['consumption'].mean()
        weekend_avg = df[df['is_weekend']]['consumption'].mean()

        if weekday_avg > 0:
            weekend_ratio = (weekend_avg - weekday_avg) / weekday_avg * 100
            direction = "above" if weekend_ratio > 0 else "below"

            insights.append(Insight(
                insight_type=InsightType.PATTERN,
                priority=Priority.MEDIUM,
                title="Weekend Consumption Pattern",
                description=f"Weekend consumption is {abs(weekend_ratio):.1f}% {direction} weekday averages",
                metric=abs(weekend_ratio),
                metric_unit="%",
                impact=f"Review weekend operations for potential savings of ₹{abs(weekend_avg - weekday_avg) * self.rate_per_kwh * 8:.2f}/weekend",
                recommendation="Review weekend equipment schedules for optimization opportunities",
                confidence=0.80
            ))

        # Morning ramp analysis
        morning_hours = df[df['hour'].between(6, 10)]
        if not morning_hours.empty:
            morning_by_hour = morning_hours.groupby('hour')['consumption'].mean()
            if len(morning_by_hour) >= 2:
                ramp_rate = (morning_by_hour.iloc[-1] - morning_by_hour.iloc[0]) / max(morning_by_hour.iloc[0], 1)

                insights.append(Insight(
                    insight_type=InsightType.PATTERN,
                    priority=Priority.MEDIUM,
                    title="Morning Ramp Pattern",
                    description=f"Consumption increases {ramp_rate*100:.1f}% during morning hours (6-10 AM)",
                    metric=ramp_rate * 100,
                    metric_unit="%",
                    impact="Staggered startup could reduce peak demand charges",
                    recommendation="Implement staggered equipment startup to reduce demand spikes",
                    confidence=0.75
                ))

        return insights

    def _analyze_trends(self, df: pd.DataFrame) -> List[Insight]:
        """Analyze consumption trends over time."""
        insights = []

        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['date'] = df['timestamp'].dt.date

        # Daily totals
        daily = df.groupby('date')['consumption'].sum()

        if len(daily) >= 7:
            # Calculate trend
            recent_avg = daily.tail(7).mean()
            previous_avg = daily.head(7).mean()

            if previous_avg > 0:
                change_pct = (recent_avg - previous_avg) / previous_avg * 100

                trend_direction = "increased" if change_pct > 0 else "decreased"

                insights.append(Insight(
                    insight_type=InsightType.TREND,
                    priority=Priority.HIGH if abs(change_pct) > 10 else Priority.MEDIUM,
                    title=f"Consumption {trend_direction.title()} Trend",
                    description=f"Recent consumption has {trend_direction} by {abs(change_pct):.1f}% compared to the previous period",
                    metric=abs(change_pct),
                    metric_unit="%",
                    impact=f"Projected annual impact: ₹{abs(recent_avg - previous_avg) * 365 * self.rate_per_kwh:.2f}",
                    recommendation="Investigate causes and implement corrective measures" if change_pct > 0 else "Continue current efficiency practices",
                    confidence=0.80
                ))

        return insights

    def _analyze_waste_impact(self, waste_analysis: Dict) -> List[Insight]:
        """Generate insights from waste analysis."""
        insights = []

        total_events = waste_analysis.get('total_events', 0)
        total_cost = waste_analysis.get('total_cost_impact', 0)

        if total_events > 0:
            priority = Priority.CRITICAL if total_events > 10 else Priority.HIGH

            insights.append(Insight(
                insight_type=InsightType.ANOMALY,
                priority=priority,
                title="Energy Waste Detected",
                description=f"{total_events} waste events detected with estimated cost impact of ₹{total_cost:.2f}",
                metric=total_events,
                metric_unit="events",
                impact=f"Addressing waste could save ₹{total_cost * 12:.2f}/year",
                recommendation="Review waste detection timeline and implement corrective actions",
                confidence=0.90
            ))

        # By type breakdown
        by_type = waste_analysis.get('by_type', {})
        if 'off_hours' in by_type:
            off_hours_cost = by_type['off_hours'].get('cost', 0)
            insights.append(Insight(
                insight_type=InsightType.OPPORTUNITY,
                priority=Priority.HIGH,
                title="Off-Hours Optimization Opportunity",
                description=f"Off-hours waste detected - potential savings of ₹{off_hours_cost * 12:.2f}/year",
                metric=off_hours_cost,
                metric_unit="₹",
                impact=f"Implementing automated shutoffs could save ₹{off_hours_cost * 12:.2f} annually",
                recommendation="Install automated timers or smart controls for non-essential equipment",
                confidence=0.85
            ))

        return insights

    def _analyze_cost_opportunities(self, cost_analysis: Dict) -> List[Insight]:
        """Generate insights from cost analysis."""
        insights = []

        # Peak vs off-peak opportunity
        period_breakdown = cost_analysis.get('period_breakdown', {})
        on_peak = period_breakdown.get('on_peak', {})
        off_peak = period_breakdown.get('off_peak', {})

        on_peak_cost = on_peak.get('cost', 0)
        off_peak_cost = off_peak.get('cost', 0)

        if on_peak_cost > off_peak_cost:
            potential_savings = on_peak_cost * 0.2  # 20% potential reduction

            insights.append(Insight(
                insight_type=InsightType.OPPORTUNITY,
                priority=Priority.HIGH,
                title="Peak Rate Optimization Opportunity",
                description=f"On-peak energy costs ₹{on_peak_cost:.2f} vs off-peak ₹{off_peak_cost:.2f}",
                metric=potential_savings,
                metric_unit="₹",
                impact=f"Shifting 20% of peak usage could save ₹{potential_savings * 12:.2f}/year",
                recommendation="Identify flexible loads that can be shifted to off-peak hours",
                confidence=0.80
            ))

        return insights

    def _analyze_health_score(self, health_score: Dict) -> List[Insight]:
        """Generate insights from health score analysis."""
        insights = []

        overall_score = health_score.get('overall_score', 0)
        status = health_score.get('status', 'Unknown')

        if overall_score < 70:
            insights.append(Insight(
                insight_type=InsightType.RISK,
                priority=Priority.HIGH if overall_score < 60 else Priority.MEDIUM,
                title="Energy Health Score Needs Attention",
                description=f"Current Energy Health Score is {overall_score} ({status})",
                metric=overall_score,
                metric_unit="score",
                impact="Low scores indicate inefficiency and potential cost overruns",
                recommendation="Review individual score components and address lowest-scoring areas first",
                confidence=0.95
            ))

        # Individual component insights
        contributors = health_score.get('contributors', [])
        for contributor in contributors:
            if contributor.get('score', 100) < 60:
                insights.append(Insight(
                    insight_type=InsightType.RECOMMENDATION,
                    priority=Priority.MEDIUM,
                    title=f"{contributor['name']} Improvement Needed",
                    description=f"{contributor['name']} score is {contributor['score']:.1f} - {contributor.get('description', '')}",
                    metric=contributor['score'],
                    metric_unit="score",
                    impact="Improving this metric will raise overall health score",
                    recommendation="Review detailed analysis for specific improvement actions",
                    confidence=0.85
                ))

        return insights

    def _analyze_forecast(self,
                          forecast: List[float],
                          historical: pd.DataFrame) -> List[Insight]:
        """Generate insights from forecast analysis."""
        insights = []

        if not forecast:
            return insights

        forecast_avg = np.mean(forecast)
        historical_avg = historical['consumption'].mean() if not historical.empty else forecast_avg

        if historical_avg > 0:
            change_pct = (forecast_avg - historical_avg) / historical_avg * 100

            direction = "higher" if change_pct > 0 else "lower"

            insights.append(Insight(
                insight_type=InsightType.TREND,
                priority=Priority.MEDIUM,
                title="Forecast Insight",
                description=f"Forecasted consumption is {abs(change_pct):.1f}% {direction} than historical average",
                metric=abs(change_pct),
                metric_unit="%",
                impact=f"Projected cost: ₹{forecast_avg * 30 * self.rate_per_kwh:.2f}/month",
                recommendation="Plan operations accordingly to optimize costs" if change_pct > 0 else "Maintain current efficiency practices",
                confidence=0.75
            ))

        # Forecast range analysis
        forecast_range = max(forecast) - min(forecast)
        forecast_cv = np.std(forecast) / max(np.mean(forecast), 1)

        if forecast_cv > 0.3:
            insights.append(Insight(
                insight_type=InsightType.RISK,
                priority=Priority.LOW,
                title="High Forecast Variability",
                description=f"Forecast shows {forecast_cv*100:.1f}% variability - moderate uncertainty in predictions",
                metric=forecast_cv * 100,
                metric_unit="%",
                impact="High variability may require contingency planning",
                recommendation="Monitor actual consumption closely and adjust forecasts as needed",
                confidence=0.70
            ))

        return insights

    def _generate_executive_summary(self,
                                    insights: List[Insight],
                                    df: pd.DataFrame) -> str:
        """Generate executive summary paragraph."""
        if not insights or df.empty:
            return "Insufficient data for analysis."

        total_consumption = df['consumption'].sum()
        avg_consumption = df['consumption'].mean()

        # Count insights by priority
        critical_count = sum(1 for i in insights if i.priority == Priority.CRITICAL)
        high_count = sum(1 for i in insights if i.priority == Priority.HIGH)

        # Calculate potential savings
        potential_savings = sum(
            i.metric * self.rate_per_kwh * 30
            for i in insights
            if i.insight_type == InsightType.OPPORTUNITY
        )

        summary_parts = [
            f"Analysis of {len(df)} consumption data points reveals total consumption of {total_consumption:.1f} kWh with an average of {avg_consumption:.1f} kWh per period.",
        ]

        if critical_count > 0:
            summary_parts.append(f"{critical_count} critical issue(s) require immediate attention.")
        if high_count > 0:
            summary_parts.append(f"{high_count} high-priority optimization opportunities identified.")

        if potential_savings > 0:
            summary_parts.append(f"Potential monthly savings of ₹{potential_savings:.2f} identified through recommended actions.")

        return " ".join(summary_parts)

    def _generate_action_items(self, insights: List[Insight]) -> List[Dict]:
        """Generate prioritized action items."""
        actions = []

        for insight in insights:
            if insight.priority in [Priority.CRITICAL, Priority.HIGH]:
                actions.append({
                    'priority': insight.priority.value,
                    'action': insight.recommendation,
                    'impact': insight.impact,
                    'category': insight.insight_type.value,
                    'confidence': insight.confidence
                })

        return actions[:10]  # Top 10 actions

    def _group_by_priority(self, insights: List[Insight]) -> Dict:
        """Group insights by priority level."""
        grouped = {'critical': [], 'high': [], 'medium': [], 'low': []}
        for insight in insights:
            grouped[insight.priority.value].append(self._insight_to_dict(insight))
        return grouped

    def _group_by_type(self, insights: List[Insight]) -> Dict:
        """Group insights by type."""
        grouped = {}
        for insight in insights:
            type_name = insight.insight_type.value
            if type_name not in grouped:
                grouped[type_name] = []
            grouped[type_name].append(self._insight_to_dict(insight))
        return grouped

    def _extract_key_metrics(self,
                             df: pd.DataFrame,
                             waste_analysis: Dict,
                             cost_analysis: Dict) -> Dict:
        """Extract key metrics for dashboard."""
        metrics = {}

        if not df.empty:
            metrics['total_consumption'] = round(df['consumption'].sum(), 2)
            metrics['average_consumption'] = round(df['consumption'].mean(), 2)
            metrics['peak_consumption'] = round(df['consumption'].max(), 2)
            metrics['min_consumption'] = round(df['consumption'].min(), 2)

        if waste_analysis:
            metrics['waste_events'] = waste_analysis.get('total_events', 0)
            metrics['waste_cost'] = round(waste_analysis.get('total_cost_impact', 0), 2)

        if cost_analysis:
            metrics['total_cost'] = round(cost_analysis.get('total_cost', 0), 2)
            metrics['average_rate'] = round(cost_analysis.get('average_rate', 9.0), 4)

        return metrics

    def _insight_to_dict(self, insight: Insight) -> Dict:
        """Convert Insight to dictionary."""
        return {
            'type': insight.insight_type.value,
            'priority': insight.priority.value,
            'title': insight.title,
            'description': insight.description,
            'metric': round(insight.metric, 2),
            'metric_unit': insight.metric_unit,
            'impact': insight.impact,
            'recommendation': insight.recommendation,
            'confidence': round(insight.confidence, 2)
        }

    def _empty_result(self) -> Dict:
        """Return empty result when no data."""
        return {
            'total_insights': 0,
            'insights': [],
            'summary': 'No data available for analysis.',
            'by_priority': {'critical': [], 'high': [], 'medium': [], 'low': []},
            'by_type': {},
            'key_metrics': {},
            'action_items': []
        }

    def generate_report_text(self) -> str:
        """Generate natural language report from insights."""
        if not self.generated_insights:
            return "No insights generated yet. Run generate_insights() first."

        report_parts = ["# Energy Intelligence Report\n"]

        # Group insights
        critical = [i for i in self.generated_insights if i.priority == Priority.CRITICAL]
        high = [i for i in self.generated_insights if i.priority == Priority.HIGH]
        medium = [i for i in self.generated_insights if i.priority == Priority.MEDIUM]

        if critical:
            report_parts.append("## Critical Alerts\n")
            for insight in critical:
                report_parts.append(f"- **{insight.title}**: {insight.description}\n")
                report_parts.append(f"  - Impact: {insight.impact}\n")
                report_parts.append(f"  - Action: {insight.recommendation}\n")

        if high:
            report_parts.append("\n## High Priority Items\n")
            for insight in high:
                report_parts.append(f"- **{insight.title}**: {insight.description}\n")

        if medium:
            report_parts.append("\n## Additional Observations\n")
            for insight in medium:
                report_parts.append(f"- {insight.description}\n")

        return "".join(report_parts)
