"""
Cost Analysis Module
====================

Calculates electricity costs using different rate periods.

Electricity costs more during peak hours, so I wanted to see:
- How much we're spending total
- How much we could save by shifting usage to off-peak times

Rate structure I used (typical Indian commercial rates in INR):
- Off-peak (10 PM - 6 AM): ₹6/kWh
- Mid-peak: ₹9/kWh  
- On-peak (8 AM - 10 PM): ₹13/kWh

These are approximate rates based on typical Indian commercial electricity
tariffs. Real rates vary by state and utility company (e.g., Tata Power
in Mumbai, BSES in Delhi).
"""

import numpy as np
import pandas as pd
from datetime import datetime, time
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class RateStructure:
    """Energy rate structure definition (values in INR)."""
    off_peak_rate: float = 6.0   # ₹/kWh
    mid_peak_rate: float = 9.0
    on_peak_rate: float = 13.0
    demand_charge: float = 1100.0  # ₹/kW

    # Peak periods (hours)
    off_peak_hours: Tuple = (22, 6)  # 10 PM - 6 AM
    mid_peak_hours: Tuple = (6, 8, 16, 17)  # 6-8 AM, 4-5 PM
    on_peak_hours: Tuple = (8, 16, 17, 22)  # 8 AM - 4 PM, 5-10 PM


class CostOptimizer:
    """
    Energy Cost Optimization Engine

    Calculates energy costs, identifies savings opportunities,
    and generates financial recommendations.
    """

    # Potential savings percentages by action
    SAVINGS_OPPORTUNITIES = {
        'peak_shaving': {
            'name': 'Peak Shaving',
            'description': 'Shift consumption from peak to off-peak hours',
            'potential_savings_pct': 0.15,
            'implementation_effort': 'Medium',
            'payback_months': 6
        },
        'hvac_optimization': {
            'name': 'HVAC Optimization',
            'description': 'Optimize heating/cooling schedules and setpoints',
            'potential_savings_pct': 0.20,
            'implementation_effort': 'Low',
            'payback_months': 3
        },
        'lighting_upgrade': {
            'name': 'LED Lighting Retrofit',
            'description': 'Replace traditional lighting with LED fixtures',
            'potential_savings_pct': 0.12,
            'implementation_effort': 'Medium',
            'payback_months': 18
        },
        'idle_elimination': {
            'name': 'Idle Equipment Elimination',
            'description': 'Reduce standby power consumption',
            'potential_savings_pct': 0.08,
            'implementation_effort': 'Low',
            'payback_months': 1
        },
        'power_factor_correction': {
            'name': 'Power Factor Correction',
            'description': 'Install capacitors to improve power factor',
            'potential_savings_pct': 0.05,
            'implementation_effort': 'High',
            'payback_months': 24
        },
        'load_balancing': {
            'name': 'Load Balancing',
            'description': 'Distribute load more evenly throughout the day',
            'potential_savings_pct': 0.10,
            'implementation_effort': 'Medium',
            'payback_months': 6
        }
    }

    def __init__(self, rate_structure: RateStructure = None):
        """
        Initialize the Cost Optimizer.

        Args:
            rate_structure: Custom rate structure (uses defaults if None)
        """
        self.rates = rate_structure or RateStructure()
        self.last_analysis = {}

    def calculate_costs(self,
                        consumption_data: pd.DataFrame,
                        include_demand: bool = True) -> Dict:
        """
        Calculate detailed energy costs.

        Args:
            consumption_data: DataFrame with 'timestamp' and 'consumption'
            include_demand: Whether to include demand charges

        Returns:
            Detailed cost breakdown
        """
        if consumption_data.empty:
            return self._empty_cost_result()

        df = consumption_data.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour

        # Categorize consumption by rate period
        df['rate_period'] = df['hour'].apply(self._get_rate_period)
        df['rate'] = df['rate_period'].map({
            'off_peak': self.rates.off_peak_rate,
            'mid_peak': self.rates.mid_peak_rate,
            'on_peak': self.rates.on_peak_rate
        })

        # Calculate costs
        df['cost'] = df['consumption'] * df['rate']

        total_consumption = df['consumption'].sum()
        total_cost = df['cost'].sum()

        # Breakdown by period
        period_breakdown = df.groupby('rate_period').agg({
            'consumption': 'sum',
            'cost': 'sum'
        }).to_dict('records') if 'rate_period' in df.columns else {}

        # Demand charge (based on peak consumption)
        demand_charge = 0
        if include_demand:
            peak_demand = df['consumption'].max()
            demand_charge = peak_demand * self.rates.demand_charge

        total_cost_with_demand = total_cost + demand_charge

        result = {
            'total_consumption_kwh': round(total_consumption, 2),
            'total_energy_cost': round(total_cost, 2),
            'demand_charge': round(demand_charge, 2),
            'total_cost': round(total_cost_with_demand, 2),
            'average_rate': round(total_cost / max(total_consumption, 1), 4),
            'period_breakdown': {
                'off_peak': {
                    'consumption': round(df[df['rate_period'] == 'off_peak']['consumption'].sum(), 2),
                    'cost': round(df[df['rate_period'] == 'off_peak']['cost'].sum(), 2),
                    'rate': self.rates.off_peak_rate
                },
                'mid_peak': {
                    'consumption': round(df[df['rate_period'] == 'mid_peak']['consumption'].sum(), 2),
                    'cost': round(df[df['rate_period'] == 'mid_peak']['cost'].sum(), 2),
                    'rate': self.rates.mid_peak_rate
                },
                'on_peak': {
                    'consumption': round(df[df['rate_period'] == 'on_peak']['consumption'].sum(), 2),
                    'cost': round(df[df['rate_period'] == 'on_peak']['cost'].sum(), 2),
                    'rate': self.rates.on_peak_rate
                }
            },
            'daily_average': round(total_consumption / max(len(df['timestamp'].dt.date.unique()), 1), 2),
            'cost_per_day': round(total_cost_with_demand / max(len(df['timestamp'].dt.date.unique()), 1), 2)
        }

        self.last_analysis = result
        return result

    def identify_savings_opportunities(self,
                                        consumption_data: pd.DataFrame,
                                        waste_events: List[Dict] = None) -> Dict:
        """
        Identify and quantify cost savings opportunities.

        Args:
            consumption_data: Energy consumption data
            waste_events: Detected waste events

        Returns:
            Savings opportunities analysis
        """
        if consumption_data.empty:
            return {'opportunities': [], 'total_potential_savings': 0}

        # Get current costs
        costs = self.calculate_costs(consumption_data)
        annual_cost = costs['total_cost'] * 365 / max(
            len(consumption_data['timestamp'].dt.date.unique()), 1
        )

        opportunities = []
        total_potential = 0

        for opp_id, opp_info in self.SAVINGS_OPPORTUNITIES.items():
            # Calculate potential savings
            potential_annual = annual_cost * opp_info['potential_savings_pct']
            potential_monthly = potential_annual / 12

            # Adjust based on current consumption patterns
            applicability = self._assess_opportunity_applicability(
                opp_id, consumption_data, waste_events
            )

            adjusted_potential = potential_annual * applicability

            opportunity = {
                'id': opp_id,
                'name': opp_info['name'],
                'description': opp_info['description'],
                'potential_annual_savings': round(adjusted_potential, 2),
                'potential_monthly_savings': round(adjusted_potential / 12, 2),
                'implementation_effort': opp_info['implementation_effort'],
                'payback_months': opp_info['payback_months'],
                'applicability_score': round(applicability * 100, 1),
                'priority': self._calculate_priority(adjusted_potential, opp_info['implementation_effort'])
            }

            opportunities.append(opportunity)
            total_potential += adjusted_potential

        # Sort by priority
        opportunities.sort(key=lambda x: x['priority'], reverse=True)

        return {
            'opportunities': opportunities,
            'total_potential_annual_savings': round(total_potential, 2),
            'total_potential_monthly_savings': round(total_potential / 12, 2),
            'current_annual_cost': round(annual_cost, 2),
            'potential_cost_after_optimization': round(annual_cost - total_potential, 2),
            'savings_percentage': round((total_potential / max(annual_cost, 1)) * 100, 1)
        }

    def calculate_roi(self,
                      investment_cost: float,
                      annual_savings: float,
                      years: int = 5) -> Dict:
        """
        Calculate ROI for energy efficiency investments.

        Args:
            investment_cost: Initial investment amount
            annual_savings: Expected annual savings
            years: Analysis period

        Returns:
            ROI analysis results
        """
        if investment_cost <= 0 or annual_savings <= 0:
            return {'roi': 0, 'payback_years': 0, 'npv': 0}

        # Simple payback
        payback_years = investment_cost / annual_savings

        # Total savings over period
        total_savings = annual_savings * years

        # ROI
        roi = ((total_savings - investment_cost) / investment_cost) * 100

        # NPV (assuming 5% discount rate)
        discount_rate = 0.05
        npv = sum([
            annual_savings / ((1 + discount_rate) ** (i + 1))
            for i in range(years)
        ]) - investment_cost

        return {
            'investment_cost': round(investment_cost, 2),
            'annual_savings': round(annual_savings, 2),
            'simple_payback_years': round(payback_years, 1),
            'roi_percent': round(roi, 1),
            'npv': round(npv, 2),
            'total_savings_5_year': round(total_savings, 2)
        }

    def forecast_budget(self,
                        consumption_data: pd.DataFrame,
                        forecast: List[float],
                        months: int = 12) -> Dict:
        """
        Generate budget forecast based on consumption forecasts.

        Args:
            consumption_data: Historical consumption
            forecast: Future consumption predictions
            months: Forecast period

        Returns:
            Budget forecast
        """
        if not forecast:
            return self._empty_budget_result()

        # Calculate average rate from historical data
        costs = self.calculate_costs(consumption_data) if not consumption_data.empty else {}
        avg_rate = costs.get('average_rate', 9.0)

        # Generate monthly forecasts
        daily_forecast = np.array(forecast)
        monthly_forecasts = []

        for month in range(months):
            # Simple extrapolation with slight growth
            growth_factor = 1 + (0.005 * month)  # 0.5% monthly growth assumption

            monthly_consumption = np.mean(daily_forecast) * 30 * growth_factor
            monthly_cost = monthly_consumption * avg_rate

            monthly_forecasts.append({
                'month': month + 1,
                'projected_consumption_kwh': round(monthly_consumption, 2),
                'projected_cost': round(monthly_cost, 2)
            })

        total_projected_consumption = sum(m['projected_consumption_kwh'] for m in monthly_forecasts)
        total_projected_cost = sum(m['projected_cost'] for m in monthly_forecasts)

        return {
            'monthly_forecasts': monthly_forecasts,
            'total_projected_consumption': round(total_projected_consumption, 2),
            'total_projected_cost': round(total_projected_cost, 2),
            'average_monthly_cost': round(total_projected_cost / months, 2)
        }

    def _get_rate_period(self, hour: int) -> str:
        """Determine rate period for a given hour."""
        off_peak_start, off_peak_end = self.rates.off_peak_hours

        if off_peak_start <= hour or hour < off_peak_end:
            return 'off_peak'

        # Check mid-peak
        mid_peak_ranges = [
            (self.rates.mid_peak_hours[0], self.rates.mid_peak_hours[1]),
            (self.rates.mid_peak_hours[2], self.rates.mid_peak_hours[3])
        ]
        for start, end in mid_peak_ranges:
            if start <= hour < end:
                return 'mid_peak'

        return 'on_peak'

    def _assess_opportunity_applicability(self,
                                          opp_id: str,
                                          df: pd.DataFrame,
                                          waste_events: List[Dict]) -> float:
        """
        Assess how applicable an opportunity is based on current patterns.

        Returns score 0-1 indicating applicability.
        """
        base_score = 0.7  # Default applicability

        if opp_id == 'peak_shaving':
            # Higher score if more peak usage
            df_copy = df.copy()
            df_copy['hour'] = pd.to_datetime(df_copy['timestamp']).dt.hour
            peak_hours = range(8, 22)
            peak_pct = df_copy[df_copy['hour'].isin(peak_hours)]['consumption'].sum() / max(df_copy['consumption'].sum(), 1)
            return min(1.0, peak_pct + 0.3)

        elif opp_id == 'idle_elimination':
            # Higher score if waste events detected
            if waste_events:
                return min(1.0, 0.5 + len(waste_events) * 0.1)
            return 0.5

        elif opp_id == 'load_balancing':
            # Higher score if consumption variance is high
            cv = df['consumption'].std() / max(df['consumption'].mean(), 1)
            return min(1.0, 0.5 + cv * 0.5)

        return base_score

    def _calculate_priority(self, savings: float, effort: str) -> float:
        """Calculate priority score for an opportunity."""
        effort_weights = {'Low': 1.2, 'Medium': 1.0, 'High': 0.8}
        return savings * effort_weights.get(effort, 1.0)

    def _empty_cost_result(self) -> Dict:
        """Return empty cost result."""
        return {
            'total_consumption_kwh': 0,
            'total_energy_cost': 0,
            'demand_charge': 0,
            'total_cost': 0,
            'average_rate': 0,
            'period_breakdown': {},
            'daily_average': 0,
            'cost_per_day': 0
        }

    def _empty_budget_result(self) -> Dict:
        """Return empty budget result."""
        return {
            'monthly_forecasts': [],
            'total_projected_consumption': 0,
            'total_projected_cost': 0,
            'average_monthly_cost': 0
        }
