"""
Anomaly Detection Module
========================

Finds unusual consumption patterns using basic statistics.

I tried to find times when energy use was unexpectedly high.
This could mean equipment left on, or something not working right.

Methods I used:
- Find values way above average (2+ standard deviations)
- Look for high usage during off-hours (nights, weekends)
- Flag sudden spikes

Limitation: I picked the thresholds based on trial and error.
A real energy analyst would know better values.
"""

import numpy as np
import pandas as pd
from datetime import datetime, time
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class WasteType(Enum):
    """Types of energy waste."""
    SPIKE = "spike"
    IDLE = "idle"
    OFF_HOURS = "off_hours"
    BASELINE_DRIFT = "baseline_drift"
    PEAK_OVERRUN = "peak_overrun"


class Severity(Enum):
    """Waste event severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class WasteEvent:
    """Represents a detected waste event."""
    timestamp: datetime
    waste_type: WasteType
    severity: Severity
    consumption: float
    expected_consumption: float
    excess_consumption: float
    cost_impact: float
    description: str
    recommendation: str


class WasteDetector:
    """
    Energy Waste Detection Engine

    Identifies anomalies and inefficiencies in energy consumption
    using statistical methods and rule-based detection.
    """

    # Default business hours
    DEFAULT_BUSINESS_HOURS = {
        'start': time(8, 0),
        'end': time(18, 0),
        'weekdays': [0, 1, 2, 3, 4]  # Monday = 0
    }

    # Severity thresholds (standard deviations)
    SEVERITY_THRESHOLDS = {
        Severity.LOW: 1.5,
        Severity.MEDIUM: 2.0,
        Severity.HIGH: 2.5,
        Severity.CRITICAL: 3.0
    }

    def __init__(self,
                 business_hours: Dict = None,
                 rate_per_kwh: float = 9.0,
                 baseline_percentile: float = 25):
        """
        Initialize the Waste Detector.

        Args:
            business_hours: Dictionary defining business hours
            rate_per_kwh: Energy cost for calculating waste cost (in INR)
            baseline_percentile: Percentile for baseline calculation
        """
        self.business_hours = business_hours or self.DEFAULT_BUSINESS_HOURS
        self.rate_per_kwh = rate_per_kwh
        self.baseline_percentile = baseline_percentile
        self.detected_events: List[WasteEvent] = []

    def detect(self,
               consumption_data: pd.DataFrame,
               threshold_multiplier: float = 1.3) -> Dict:
        """
        Run comprehensive waste detection.

        Args:
            consumption_data: DataFrame with 'timestamp' and 'consumption'
            threshold_multiplier: Multiplier for spike detection

        Returns:
            Waste detection results
        """
        if consumption_data.empty or len(consumption_data) < 24:
            return self._empty_result()

        df = consumption_data.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Calculate statistics
        mean_consumption = df['consumption'].mean()
        std_consumption = df['consumption'].std()
        baseline = df['consumption'].quantile(self.baseline_percentile / 100)

        events = []

        # Run all detection methods
        events.extend(self._detect_spikes(df, mean_consumption, std_consumption, threshold_multiplier))
        events.extend(self._detect_idle_waste(df, baseline))
        events.extend(self._detect_off_hours_waste(df, baseline))

        # Sort by timestamp
        events.sort(key=lambda x: x.timestamp)

        # Store for later reference
        self.detected_events = events

        # Calculate summary metrics
        total_waste_kwh = sum(e.excess_consumption for e in events)
        total_cost_impact = sum(e.cost_impact for e in events)

        # Group by type
        by_type = {}
        for event in events:
            type_name = event.waste_type.value
            if type_name not in by_type:
                by_type[type_name] = {'count': 0, 'kwh': 0, 'cost': 0}
            by_type[type_name]['count'] += 1
            by_type[type_name]['kwh'] += event.excess_consumption
            by_type[type_name]['cost'] += event.cost_impact

        # Group by severity
        by_severity = {}
        for event in events:
            sev_name = event.severity.value
            if sev_name not in by_severity:
                by_severity[sev_name] = {'count': 0, 'kwh': 0}
            by_severity[sev_name]['count'] += 1
            by_severity[sev_name]['kwh'] += event.excess_consumption

        # Calculate waste score (inverse)
        waste_rate = len(events) / max(len(df), 1) * 100
        waste_score = max(0, 100 - waste_rate)

        return {
            'total_events': len(events),
            'total_waste_kwh': round(total_waste_kwh, 2),
            'total_cost_impact': round(total_cost_impact, 2),
            'waste_rate': round(waste_rate, 2),
            'waste_score': round(waste_score, 1),
            'events': [self._event_to_dict(e) for e in events],
            'by_type': {k: {k2: round(v2, 2) for k2, v2 in v.items()}
                       for k, v in by_type.items()},
            'by_severity': {k: {k2: round(v2, 2) for k2, v2 in v.items()}
                           for k, v in by_severity.items()},
            'statistics': {
                'mean_consumption': round(mean_consumption, 2),
                'std_consumption': round(std_consumption, 2),
                'baseline_consumption': round(baseline, 2),
                'peak_consumption': round(df['consumption'].max(), 2),
                'min_consumption': round(df['consumption'].min(), 2)
            },
            'recommendations': self._generate_waste_recommendations(events, by_type)
        }

    def _detect_spikes(self,
                       df: pd.DataFrame,
                       mean: float,
                       std: float,
                       multiplier: float) -> List[WasteEvent]:
        """Detect consumption spikes exceeding thresholds."""
        events = []

        if std == 0:
            return events

        threshold = mean + multiplier * std

        for idx, row in df.iterrows():
            if row['consumption'] > threshold:
                # Determine severity
                z_score = (row['consumption'] - mean) / std
                severity = self._determine_severity(z_score)

                excess = row['consumption'] - mean
                cost_impact = excess * self.rate_per_kwh

                event = WasteEvent(
                    timestamp=row['timestamp'],
                    waste_type=WasteType.SPIKE,
                    severity=severity,
                    consumption=row['consumption'],
                    expected_consumption=mean,
                    excess_consumption=excess,
                    cost_impact=cost_impact,
                    description=f"Spike of {row['consumption']:.1f} kWh detected ({z_score:.1f}x normal)",
                    recommendation="Investigate equipment startup, HVAC cycling, or unusual load"
                )
                events.append(event)

        return events

    def _detect_idle_waste(self,
                           df: pd.DataFrame,
                           baseline: float) -> List[WasteEvent]:
        """Detect idle consumption during business hours."""
        events = []

        df_copy = df.copy()
        df_copy['hour'] = df_copy['timestamp'].dt.hour
        df_copy['day_of_week'] = df_copy['timestamp'].dt.dayofweek

        # Define idle threshold (low consumption during business hours)
        idle_threshold = baseline * 0.1  # 10% of baseline

        for idx, row in df_copy.iterrows():
            is_business_hours = (
                self.business_hours['start'].hour <= row['hour'] < self.business_hours['end'].hour and
                row['day_of_week'] in self.business_hours['weekdays']
            )

            if is_business_hours and row['consumption'] < idle_threshold:
                excess = baseline - row['consumption']
                cost_impact = excess * self.rate_per_kwh * 0.5  # Partial impact

                event = WasteEvent(
                    timestamp=row['timestamp'],
                    waste_type=WasteType.IDLE,
                    severity=Severity.LOW,
                    consumption=row['consumption'],
                    expected_consumption=baseline,
                    excess_consumption=excess,
                    cost_impact=cost_impact,
                    description=f"Potential idle equipment during business hours: {row['consumption']:.1f} kWh",
                    recommendation="Check if equipment is running unnecessarily"
                )
                events.append(event)

        return events

    def _detect_off_hours_waste(self,
                                df: pd.DataFrame,
                                baseline: float) -> List[WasteEvent]:
        """Detect unusual consumption outside business hours."""
        events = []

        df_copy = df.copy()
        df_copy['hour'] = df_copy['timestamp'].dt.hour
        df_copy['day_of_week'] = df_copy['timestamp'].dt.dayofweek

        # Off-hours threshold
        off_hours_threshold = baseline * 0.3  # 30% of baseline

        for idx, row in df_copy.iterrows():
            is_off_hours = (
                row['hour'] < self.business_hours['start'].hour or
                row['hour'] >= self.business_hours['end'].hour or
                row['day_of_week'] not in self.business_hours['weekdays']
            )

            if is_off_hours and row['consumption'] > off_hours_threshold:
                excess = row['consumption'] - off_hours_threshold
                cost_impact = excess * self.rate_per_kwh

                # Determine severity based on how much above threshold
                ratio = row['consumption'] / off_hours_threshold
                severity = Severity.HIGH if ratio > 2 else Severity.MEDIUM

                event = WasteEvent(
                    timestamp=row['timestamp'],
                    waste_type=WasteType.OFF_HOURS,
                    severity=severity,
                    consumption=row['consumption'],
                    expected_consumption=off_hours_threshold,
                    excess_consumption=excess,
                    cost_impact=cost_impact,
                    description=f"Off-hours consumption detected: {row['consumption']:.1f} kWh",
                    recommendation="Check for equipment left on, security systems, or after-hours operations"
                )
                events.append(event)

        return events

    def _determine_severity(self, z_score: float) -> Severity:
        """Determine severity based on z-score."""
        abs_z = abs(z_score)
        if abs_z >= self.SEVERITY_THRESHOLDS[Severity.CRITICAL]:
            return Severity.CRITICAL
        elif abs_z >= self.SEVERITY_THRESHOLDS[Severity.HIGH]:
            return Severity.HIGH
        elif abs_z >= self.SEVERITY_THRESHOLDS[Severity.MEDIUM]:
            return Severity.MEDIUM
        else:
            return Severity.LOW

    def _event_to_dict(self, event: WasteEvent) -> Dict:
        """Convert WasteEvent to dictionary."""
        return {
            'timestamp': event.timestamp.isoformat(),
            'type': event.waste_type.value,
            'severity': event.severity.value,
            'consumption': round(event.consumption, 2),
            'expected': round(event.expected_consumption, 2),
            'excess': round(event.excess_consumption, 2),
            'cost_impact': round(event.cost_impact, 2),
            'description': event.description,
            'recommendation': event.recommendation
        }

    def _generate_waste_recommendations(self,
                                        events: List[WasteEvent],
                                        by_type: Dict) -> List[Dict]:
        """Generate recommendations based on waste patterns."""
        recommendations = []

        # Spike recommendations
        if by_type.get('spike', {}).get('count', 0) > 3:
            recommendations.append({
                'priority': 'high',
                'category': 'Spike Management',
                'action': 'Install soft starters on major equipment to reduce startup spikes',
                'potential_savings': f"₹{by_type['spike']['cost']:.2f} estimated",
                'effort': 'Medium'
            })

        # Off-hours recommendations
        if by_type.get('off_hours', {}).get('count', 0) > 0:
            recommendations.append({
                'priority': 'high',
                'category': 'Off-Hours Management',
                'action': 'Implement automated equipment shutoff schedules',
                'potential_savings': f"₹{by_type['off_hours']['cost']:.2f} estimated",
                'effort': 'Low'
            })

        # Idle recommendations
        if by_type.get('idle', {}).get('count', 0) > 0:
            recommendations.append({
                'priority': 'medium',
                'category': 'Equipment Efficiency',
                'action': 'Audit equipment scheduling to match actual usage patterns',
                'potential_savings': f"₹{by_type['idle']['cost']:.2f} estimated",
                'effort': 'Low'
            })

        return recommendations

    def _empty_result(self) -> Dict:
        """Return empty result when no data."""
        return {
            'total_events': 0,
            'total_waste_kwh': 0,
            'total_cost_impact': 0,
            'waste_rate': 0,
            'waste_score': 100,
            'events': [],
            'by_type': {},
            'by_severity': {},
            'statistics': {},
            'recommendations': []
        }

    def get_waste_timeline(self,
                           consumption_data: pd.DataFrame) -> Dict:
        """
        Generate annotated timeline for waste visualization.

        Args:
            consumption_data: DataFrame with consumption data

        Returns:
            Timeline data with waste annotations
        """
        if not self.detected_events:
            self.detect(consumption_data)

        df = consumption_data.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Create annotation markers
        annotations = []
        for event in self.detected_events:
            annotations.append({
                'x': event.timestamp.isoformat(),
                'y': event.consumption,
                'text': f"{event.waste_type.value}: {event.severity.value}",
                'color': self._get_severity_color(event.severity)
            })

        return {
            'timestamps': df['timestamp'].dt.strftime('%Y-%m-%d %H:%M').tolist(),
            'consumption': df['consumption'].tolist(),
            'annotations': annotations
        }

    def _get_severity_color(self, severity: Severity) -> str:
        """Get color for severity level."""
        colors = {
            Severity.LOW: '#FFC107',
            Severity.MEDIUM: '#FF9800',
            Severity.HIGH: '#FF5722',
            Severity.CRITICAL: '#F44336'
        }
        return colors.get(severity, '#9E9E9E')
