/**
 * WattWise: Energy Intelligence Platform
 * Professional Dashboard JavaScript
 * Version 2.0
 */

// ==================== Global State ====================
const state = {
    modelTrained: false,
    dataLoaded: false,
    currentPage: 'executive',
    lastForecast: [],
    consumptionData: null,
    darkMode: localStorage.getItem('theme') === 'dark'
};

// ==================== Initialization ====================
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

function initializeApp() {
    // Apply theme
    if (state.darkMode) {
        document.body.classList.add('dark-mode');
    }

    // Setup event listeners
    setupEventListeners();

    // Initialize Plotly defaults
    initializePlotlyDefaults();

    // Load initial data
    checkSystemStatus();
    loadTips();

    console.log('WattWise initialized');
}

function setupEventListeners() {
    // Navigation
    document.querySelectorAll('.nav-item').forEach(item => {
        item.addEventListener('click', function() {
            navigateToPage(this.dataset.page);
        });
    });

    // Theme toggle
    document.getElementById('themeToggle').addEventListener('click', toggleTheme);

    // Upload
    document.getElementById('uploadTrigger').addEventListener('click', openUploadModal);
    document.getElementById('closeModal').addEventListener('click', closeUploadModal);
    document.getElementById('uploadZone').addEventListener('click', () => document.getElementById('fileInput').click());
    document.getElementById('fileInput').addEventListener('change', handleFileUpload);

    // Drag and drop
    const uploadZone = document.getElementById('uploadZone');
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });
    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });
    uploadZone.addEventListener('drop', handleFileDrop);

    // Menu toggle (mobile)
    document.getElementById('menuToggle').addEventListener('click', toggleSidebar);

    // Forecast
    document.getElementById('generateForecastBtn').addEventListener('click', generateForecast);

    // Modal close on outside click
    document.getElementById('uploadModal').addEventListener('click', function(e) {
        if (e.target === this) closeUploadModal();
    });
}

function initializePlotlyDefaults() {
    // Set default Plotly configuration
    window.PlotlyConfig = {
        responsive: true,
        displayModeBar: true,
        modeBarButtonsToRemove: ['lasso2d', 'select2d']
    };
}

// ==================== Navigation ====================
function navigateToPage(pageId) {
    // Update nav items
    document.querySelectorAll('.nav-item').forEach(item => {
        item.classList.toggle('active', item.dataset.page === pageId);
    });

    // Update pages
    document.querySelectorAll('.page').forEach(page => {
        page.classList.toggle('active', page.id === `page-${pageId}`);
    });

    // Update title
    const titles = {
        'executive': 'Executive Overview',
        'consumption': 'Consumption Intelligence',
        'waste': 'Waste Detection',
        'forecast': 'Forecasting Center',
        'optimization': 'Optimization Center'
    };
    document.getElementById('pageTitle').textContent = titles[pageId] || 'Dashboard';

    // Close mobile sidebar
    document.getElementById('sidebar').classList.remove('active');

    // Load page data
    state.currentPage = pageId;
    loadPageData(pageId);
}

function loadPageData(pageId) {
    switch(pageId) {
        case 'executive':
            loadExecutiveDashboard();
            break;
        case 'consumption':
            loadConsumptionIntelligence();
            break;
        case 'waste':
            loadWasteDetection();
            break;
        case 'forecast':
            loadForecastingCenter();
            break;
        case 'optimization':
            loadOptimizationCenter();
            break;
    }
}

// ==================== Theme Toggle ====================
function toggleTheme() {
    state.darkMode = !state.darkMode;
    document.body.classList.toggle('dark-mode', state.darkMode);
    localStorage.setItem('theme', state.darkMode ? 'dark' : 'light');

    // Update theme button icon
    const icon = document.querySelector('#themeToggle i');
    icon.className = state.darkMode ? 'fas fa-sun' : 'fas fa-moon';

    // Redraw charts with new theme
    redrawAllCharts();
}

// ==================== Sidebar Toggle ====================
function toggleSidebar() {
    document.getElementById('sidebar').classList.toggle('active');
}

// ==================== Upload Modal ====================
function openUploadModal() {
    document.getElementById('uploadModal').classList.add('active');
}

function closeUploadModal() {
    document.getElementById('uploadModal').classList.remove('active');
}

function handleFileDrop(e) {
    e.preventDefault();
    document.getElementById('uploadZone').classList.remove('dragover');

    const file = e.dataTransfer.files[0];
    if (file && file.name.endsWith('.csv')) {
        uploadFile(file);
    } else {
        showUploadError('Please upload a CSV file');
    }
}

async function handleFileUpload(e) {
    const file = e.target.files[0];
    if (file) {
        uploadFile(file);
    }
}

async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    showUploadStatus('Uploading and processing...', 'loading');

    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            state.modelTrained = true;
            state.dataLoaded = true;

            showUploadStatus(
                `Successfully processed ${data.samples} data points<br>
                 Date range: ${data.date_range}<br>
                 Total consumption: ${data.total_consumption} kWh`,
                'success'
            );

            updateStatusIndicator(true);
            updateLastUpdate();

            // Load dashboard data
            setTimeout(() => {
                closeUploadModal();
                loadExecutiveDashboard();
            }, 1500);

        } else {
            showUploadError(data.error || 'Upload failed');
        }
    } catch (error) {
        showUploadError('Upload failed: ' + error.message);
    }
}

function showUploadStatus(message, type) {
    const statusDiv = document.getElementById('uploadStatus');
    statusDiv.innerHTML = `<div class="${type}-message">${message}</div>`;
}

function showUploadError(message) {
    showUploadStatus(message, 'error');
}

// ==================== System Status ====================
async function checkSystemStatus() {
    try {
        const response = await fetch('/api/status');
        const data = await response.json();

        state.modelTrained = data.model_trained;
        state.dataLoaded = data.data_loaded;

        updateStatusIndicator(data.data_loaded);

        if (data.data_loaded) {
            loadExecutiveDashboard();
        }
    } catch (error) {
        console.error('Status check failed:', error);
    }
}

function updateStatusIndicator(active) {
    const indicator = document.getElementById('statusIndicator');
    const dot = indicator.querySelector('.status-dot');
    const text = indicator.querySelector('.status-text');

    dot.classList.toggle('active', active);
    text.textContent = active ? 'Data Loaded' : 'No Data';
}

function updateLastUpdate() {
    document.getElementById('lastUpdate').textContent =
        `Last updated: ${new Date().toLocaleTimeString()}`;
}

// ==================== Executive Dashboard ====================
async function loadExecutiveDashboard() {
    if (!state.dataLoaded) return;

    try {
        const response = await fetch('/api/dashboard/executive');
        if (!response.ok) return;

        const data = await response.json();

        // Update KPI cards
        updateKPICards(data.kpi_cards);

        // Update health score
        updateHealthScore(data.health_score_detail);

        // Update quick insights
        updateQuickInsights(data.quick_insights);

        // Update savings potential
        document.getElementById('savingsPotential').textContent =
            `₹${data.kpi_cards.savings_potential.value}`;

        // Update period info
        document.getElementById('periodStart').textContent = data.period.start.split('T')[0];
        document.getElementById('periodEnd').textContent = data.period.end.split('T')[0];
        document.getElementById('dataPoints').textContent = data.period.data_points;

        // Load consumption trend chart
        await loadConsumptionTrendChart();

    } catch (error) {
        console.error('Failed to load executive dashboard:', error);
    }
}

function updateKPICards(kpis) {
    document.getElementById('kpiTotalConsumption').textContent =
        formatNumber(kpis.total_consumption.value);
    document.getElementById('kpiEstimatedCost').textContent =
        `₹${formatNumber(kpis.estimated_cost.value)}`;
    document.getElementById('kpiForecast').textContent =
        formatNumber(kpis.forecast_consumption.value);
    document.getElementById('kpiWasteEvents').textContent =
        kpis.waste_events.value;
}

function updateHealthScore(healthData) {
    const score = healthData.overall_score || 0;
    document.getElementById('healthScoreValue').textContent = score;
    document.getElementById('healthScoreStatus').textContent = healthData.status || 'No Data';

    // Update score color
    const scoreElement = document.getElementById('healthScoreValue');
    scoreElement.style.color = healthData.status_color || '#6B7280';

    // Update contributors
    const contributorsDiv = document.getElementById('healthContributors');
    if (healthData.contributors && healthData.contributors.length > 0) {
        contributorsDiv.innerHTML = healthData.contributors.map(c => `
            <div class="contributor-item">
                <h4>${c.name}</h4>
                <span class="score" style="color: ${c.impact === 'positive' ? '#00A884' : '#FF3B30'}">${c.score}</span>
            </div>
        `).join('');
    }

    // Draw gauge chart
    drawHealthScoreGauge(score);
}

function drawHealthScoreGauge(score) {
    const data = [{
        type: 'indicator',
        mode: 'gauge+number',
        value: score,
        gauge: {
            axis: { range: [0, 100], ticksuffix: '' },
            bar: { color: getHealthScoreColor(score) },
            steps: [
                { range: [0, 60], color: 'rgba(255, 59, 48, 0.2)' },
                { range: [60, 80], color: 'rgba(255, 149, 0, 0.2)' },
                { range: [80, 100], color: 'rgba(0, 168, 132, 0.2)' }
            ]
        },
        domain: { x: [0, 1], y: [0, 1] }
    }];

    const layout = getChartLayout('Health Score', { height: 250 });
    Plotly.newPlot('healthScoreGauge', data, layout, getPlotlyConfig());
}

function getHealthScoreColor(score) {
    if (score >= 80) return '#00A884';
    if (score >= 60) return '#FF9500';
    return '#FF3B30';
}

function updateQuickInsights(insights) {
    const container = document.getElementById('quickInsights');
    if (!insights || insights.length === 0) {
        container.innerHTML = '<p class="no-data">No insights available</p>';
        return;
    }

    container.innerHTML = insights.map(insight => `
        <div class="insight-item ${insight.priority}-priority">
            <h4>${insight.action || 'Recommendation'}</h4>
            <p>${insight.impact || ''}</p>
        </div>
    `).join('');
}

async function loadConsumptionTrendChart() {
    try {
        const response = await fetch('/api/history/full');
        const data = await response.json();

        if (data.timestamps && data.timestamps.length > 0) {
            const trace = {
                x: data.timestamps,
                y: data.consumption,
                type: 'scatter',
                mode: 'lines',
                name: 'Consumption',
                line: { color: '#00A884', width: 2 },
                fill: 'tozeroy',
                fillcolor: 'rgba(0, 168, 132, 0.1)'
            };

            const layout = getChartLayout('Consumption Trend', {
                xaxis: { title: 'Time' },
                yaxis: { title: 'Consumption (kWh)' }
            });

            Plotly.newPlot('consumptionTrendChart', [trace], layout, getPlotlyConfig());
        }
    } catch (error) {
        console.error('Failed to load trend chart:', error);
    }
}

// ==================== Consumption Intelligence ====================
async function loadConsumptionIntelligence() {
    if (!state.dataLoaded) return;

    try {
        const response = await fetch('/api/patterns');
        const data = await response.json();

        // Hourly pattern
        drawHourlyPattern(data.hourly_patterns);

        // Daily pattern
        drawDailyPattern(data.daily_patterns);

        // Weekly pattern
        drawWeeklyPattern(data.weekly_patterns);

        // Statistics
        updateStatistics(data.statistics);

    } catch (error) {
        console.error('Failed to load consumption intelligence:', error);
    }
}

function drawHourlyPattern(data) {
    if (!data || !data.chart_data) return;

    const trace = {
        x: data.chart_data.hours,
        y: data.chart_data.averages,
        type: 'bar',
        marker: { color: '#0066B3' }
    };

    const layout = getChartLayout('Average Consumption by Hour', {
        xaxis: { title: 'Hour of Day' },
        yaxis: { title: 'Average Consumption (kWh)' }
    });

    Plotly.newPlot('hourlyPatternChart', [trace], layout, getPlotlyConfig());
}

function drawDailyPattern(data) {
    if (!data || !data.chart_data) return;

    const trace = {
        x: data.chart_data.dates,
        y: data.chart_data.totals,
        type: 'scatter',
        mode: 'lines+markers',
        line: { color: '#00A884', width: 2 }
    };

    const layout = getChartLayout('Daily Consumption', {
        xaxis: { title: 'Date' },
        yaxis: { title: 'Total Consumption (kWh)' }
    });

    Plotly.newPlot('dailyPatternChart', [trace], layout, getPlotlyConfig());
}

function drawWeeklyPattern(data) {
    if (!data || !data.chart_data) return;

    const trace = {
        x: data.chart_data.days,
        y: data.chart_data.averages,
        type: 'bar',
        marker: {
            color: data.chart_data.averages.map((v, i) =>
                i < 5 ? '#0066B3' : '#00A884'
            )
        }
    };

    const layout = getChartLayout('Average by Day of Week', {
        xaxis: { title: 'Day' },
        yaxis: { title: 'Average Consumption (kWh)' }
    });

    Plotly.newPlot('weeklyPatternChart', [trace], layout, getPlotlyConfig());
}

function updateStatistics(stats) {
    if (!stats) return;

    const container = document.getElementById('statsSummary');
    container.innerHTML = `
        <div class="stat-box"><span class="label">Mean</span><span class="value">${stats.mean}</span></div>
        <div class="stat-box"><span class="label">Median</span><span class="value">${stats.median}</span></div>
        <div class="stat-box"><span class="label">Std Dev</span><span class="value">${stats.std_dev}</span></div>
        <div class="stat-box"><span class="label">Min</span><span class="value">${stats.min}</span></div>
        <div class="stat-box"><span class="label">Max</span><span class="value">${stats.max}</span></div>
        <div class="stat-box"><span class="label">Count</span><span class="value">${stats.count}</span></div>
    `;
}

// ==================== Waste Detection ====================
async function loadWasteDetection() {
    if (!state.dataLoaded) return;

    try {
        const response = await fetch('/api/waste');
        const data = await response.json();

        // Update KPIs
        document.getElementById('wasteEventsCount').textContent = data.total_events;
        document.getElementById('wasteCostImpact').textContent = `₹${data.total_cost_impact}`;
        document.getElementById('wasteRate').textContent = `$data.waste_rate}%`;

        // Draw waste timeline
        drawWasteTimeline(data);

        // Draw waste by type
        drawWasteByType(data.by_type);

        // Draw waste by severity
        drawWasteBySeverity(data.by_severity);

        // Update events list
        updateWasteEventsList(data.events);

    } catch (error) {
        console.error('Failed to load waste detection:', error);
    }
}

function drawWasteTimeline(data) {
    if (!data.events || data.events.length === 0) return;

    // Load full timeline
    fetch('/api/waste/timeline')
        .then(res => res.json())
        .then(timelineData => {
            const trace = {
                x: timelineData.timestamps,
                y: timelineData.consumption,
                type: 'scatter',
                mode: 'lines',
                name: 'Consumption',
                line: { color: '#0066B3', width: 1 }
            };

            // Add waste event markers
            const annotations = timelineData.annotations || [];
            const wasteTrace = {
                x: annotations.map(a => a.x),
                y: annotations.map(a => a.y),
                mode: 'markers',
                type: 'scatter',
                name: 'Waste Events',
                marker: {
                    color: annotations.map(a => a.color),
                    size: 10,
                    symbol: 'triangle-up'
                }
            };

            const layout = getChartLayout('Consumption with Waste Events', {
                xaxis: { title: 'Time' },
                yaxis: { title: 'Consumption (kWh)' }
            });

            Plotly.newPlot('wasteTimelineChart', [trace, wasteTrace], layout, getPlotlyConfig());
        });
}

function drawWasteByType(data) {
    if (!data || Object.keys(data).length === 0) return;

    const types = Object.keys(data);
    const values = types.map(t => data[t].count);

    const trace = {
        labels: types.map(t => t.charAt(0).toUpperCase() + t.slice(1)),
        values: values,
        type: 'pie',
        marker: { colors: ['#FF3B30', '#FF9500', '#00A884'] }
    };

    const layout = getChartLayout('Waste by Type');
    Plotly.newPlot('wasteByTypeChart', [trace], layout, getPlotlyConfig());
}

function drawWasteBySeverity(data) {
    if (!data || Object.keys(data).length === 0) return;

    const severities = Object.keys(data);
    const values = severities.map(s => data[s].count);

    const trace = {
        x: severities.map(s => s.charAt(0).toUpperCase() + s.slice(1)),
        y: values,
        type: 'bar',
        marker: {
            color: severities.map(s => {
                switch(s) {
                    case 'critical': return '#FF3B30';
                    case 'high': return '#FF9500';
                    case 'medium': return '#FFC107';
                    default: return '#00A884';
                }
            })
        }
    };

    const layout = getChartLayout('Waste by Severity', {
        xaxis: { title: 'Severity' },
        yaxis: { title: 'Count' }
    });

    Plotly.newPlot('wasteBySeverityChart', [trace], layout, getPlotlyConfig());
}

function updateWasteEventsList(events) {
    const container = document.getElementById('wasteEventsList');
    if (!events || events.length === 0) {
        container.innerHTML = '<p class="no-data">No waste events detected</p>';
        return;
    }

    container.innerHTML = events.slice(0, 10).map(event => `
        <div class="waste-event ${event.severity}">
            <div class="waste-event-icon">
                <i class="fas fa-exclamation-triangle" style="color: ${getSeverityColor(event.severity)}"></i>
            </div>
            <div class="waste-event-content">
                <h4>${event.description}</h4>
                <p>${event.timestamp} - ${event.recommendation}</p>
            </div>
        </div>
    `).join('');
}

function getSeverityColor(severity) {
    const colors = {
        'critical': '#FF3B30',
        'high': '#FF9500',
        'medium': '#FFC107',
        'low': '#00A884'
    };
    return colors[severity] || '#6B7280';
}

// ==================== Forecasting Center ====================
async function loadForecastingCenter() {
    if (!state.dataLoaded) return;

    // Load existing forecast if available
    if (state.lastForecast.length > 0) {
        displayForecast(state.lastForecast);
    }

    // Load model comparison
    loadModelComparison();

    // Load feature importance
    loadFeatureImportance();
}

async function generateForecast() {
    if (!state.modelTrained) {
        alert('Please upload and train model first');
        return;
    }

    const days = parseInt(document.getElementById('forecastDays').value);

    try {
        const response = await fetch('/api/forecast', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ days: days })
        });

        const data = await response.json();

        if (response.ok) {
            state.lastForecast = data.predictions;
            displayForecast(data);

            // Update stats
            document.getElementById('forecastMean').textContent = data.statistics.mean;
            document.getElementById('forecastStd').textContent = data.statistics.std_dev;
            document.getElementById('forecastMin').textContent = data.statistics.min;
            document.getElementById('forecastMax').textContent = data.statistics.max;

        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        alert('Forecast generation failed: ' + error.message);
    }
}

function displayForecast(data) {
    const predictions = data.predictions;
    const days = predictions.length;

    // Main forecast trace
    const forecastTrace = {
        x: Array.from({length: days}, (_, i) => `Day ${i+1}`),
        y: predictions,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Forecast',
        line: { color: '#00A884', width: 3 },
        marker: { size: 8 }
    };

    // Confidence interval
    let traces = [forecastTrace];

    if (data.confidence_interval) {
        const upperTrace = {
            x: Array.from({length: days}, (_, i) => `Day ${i+1}`),
            y: data.confidence_interval.upper,
            type: 'scatter',
            mode: 'lines',
            name: 'Upper Bound',
            line: { color: '#00A884', width: 0, dash: 'dash' },
            showlegend: false
        };

        const lowerTrace = {
            x: Array.from({length: days}, (_, i) => `Day ${i+1}`),
            y: data.confidence_interval.lower,
            type: 'scatter',
            mode: 'lines',
            name: 'Lower Bound',
            line: { color: '#00A884', width: 0, dash: 'dash' },
            fill: 'tonexty',
            fillcolor: 'rgba(0, 168, 132, 0.2)',
            showlegend: false
        };

        traces = [lowerTrace, upperTrace, forecastTrace];
    }

    const layout = getChartLayout(`$days}-Day Energy Forecast`, {
        xaxis: { title: 'Forecast Period' },
        yaxis: { title: 'Consumption (kWh)' }
    });

    Plotly.newPlot('forecastChart', traces, layout, getPlotlyConfig());
}

async function loadModelComparison() {
    try {
        const response = await fetch('/api/forecast/comparison');
        const data = await response.json();

        if (data.models) {
            const traces = data.models.map((model, index) => ({
                x: Array.from({length: model.predictions.length}, (_, i) => `Day ${i+1}`),
                y: model.predictions,
                type: 'scatter',
                mode: 'lines',
                name: model.name,
                line: { color: ['#00A884', '#0066B3', '#FF9500'][index], width: 2 }
            }));

            const layout = getChartLayout('Model Comparison', {
                xaxis: { title: 'Forecast Period' },
                yaxis: { title: 'Consumption (kWh)' }
            });

            Plotly.newPlot('modelComparisonChart', traces, layout, getPlotlyConfig());
        }
    } catch (error) {
        console.error('Failed to load model comparison:', error);
    }
}

async function loadFeatureImportance() {
    try {
        const response = await fetch('/api/explain', { method: 'POST' });
        const data = await response.json();

        if (data.features && data.features.length > 0) {
            const trace = {
                x: data.importance,
                y: data.features,
                type: 'bar',
                orientation: 'h',
                marker: { color: '#00A884' }
            };

            const layout = getChartLayout('Feature Importance', {
                xaxis: { title: 'Importance' },
                yaxis: { title: '' }
            });

            Plotly.newPlot('featureImportanceChart', [trace], layout, getPlotlyConfig());
        }
    } catch (error) {
        console.error('Failed to load feature importance:', error);
    }
}

// ==================== Optimization Center ====================
async function loadOptimizationCenter() {
    if (!state.dataLoaded) return;

    try {
        // Load savings opportunities
        const savingsResponse = await fetch('/api/costs/savings');
        const savingsData = await savingsResponse.json();

        // Update savings KPIs
        document.getElementById('monthlySavings').textContent =
            `₹${formatNumber(savingsData.total_potential_monthly_savings)}`;
        document.getElementById('annualSavings').textContent =
            `₹${formatNumber(savingsData.total_potential_annual_savings)}`;

        // Update opportunities list
        updateOpportunitiesList(savingsData.opportunities);

        // Load cost breakdown
        loadCostBreakdown();

        // Load recommendations
        loadRecommendations();

    } catch (error) {
        console.error('Failed to load optimization center:', error);
    }
}

function updateOpportunitiesList(opportunities) {
    const container = document.getElementById('opportunitiesList');
    if (!opportunities || opportunities.length === 0) {
        container.innerHTML = '<p class="no-data">No opportunities identified</p>';
        return;
    }

    container.innerHTML = opportunities.slice(0, 6).map(opp => `
        <div class="opportunity-item">
            <div class="opportunity-info">
                <h4>${opp.name}</h4>
                <p>${opp.description}</p>
            </div>
            <div class="opportunity-savings">
                <span class="amount">₹${formatNumber(opp.potential_monthly_savings)}</span>
                <span class="label">/month</span>
            </div>
        </div>
    `).join('');
}

async function loadCostBreakdown() {
    try {
        const response = await fetch('/api/costs');
        const data = await response.json();

        if (data.period_breakdown) {
            const breakdown = data.period_breakdown;
            const labels = Object.keys(breakdown).map(k => k.replace('_', ' ').toUpperCase());
            const values = Object.keys(breakdown).map(k => breakdown[k].cost);

            const trace = {
                labels: labels,
                values: values,
                type: 'pie',
                marker: { colors: ['#00A884', '#0066B3', '#FF9500'] }
            };

            const layout = getChartLayout('Cost by Rate Period');
            Plotly.newPlot('costBreakdownChart', [trace], layout, getPlotlyConfig());
        }
    } catch (error) {
        console.error('Failed to load cost breakdown:', error);
    }
}

async function loadRecommendations() {
    try {
        const response = await fetch('/api/recommendations');
        const data = await response.json();

        const container = document.getElementById('recommendationsList');
        if (!data.recommendations || data.recommendations.length === 0) {
            container.innerHTML = '<p class="no-data">No recommendations available</p>';
            return;
        }

        container.innerHTML = data.recommendations.slice(0, 5).map(rec => `
            <div class="recommendation-item ${rec.priority}-priority">
                <div class="recommendation-icon">
                    <i class="fas fa-lightbulb"></i>
                </div>
                <div class="recommendation-content">
                    <h4>${rec.name || rec.title || 'Recommendation'}</h4>
                    <p>${rec.description || rec.action || ''}</p>
                    ${rec.potential_savings ? `<div class="recommendation-meta"><span>Savings: ${rec.potential_savings}</span></div>` : ''}
                </div>
            </div>
        `).join('');

    } catch (error) {
        console.error('Failed to load recommendations:', error);
    }
}

// ==================== Tips ====================
async function loadTips() {
    try {
        const response = await fetch('/api/tips');
        const tips = await response.json();

        const container = document.getElementById('tipsGrid');
        container.innerHTML = tips.map(tip => `
            <div class="tip-card">
                <h4>${tip.title}</h4>
                <p>${tip.description}</p>
                <div class="tip-meta">
                    <span>Savings: ${tip.potential_savings}</span>
                    <span>Effort: ${tip.effort}</span>
                </div>
            </div>
        `).join('');
    } catch (error) {
        console.error('Failed to load tips:', error);
    }
}

// ==================== Utility Functions ====================
function getChartLayout(title, options = {}) {
    const isDark = document.body.classList.contains('dark-mode');
    const bgColor = 'rgba(0,0,0,0)';
    const fontColor = isDark ? '#F8FAFC' : '#1E293B';
    const gridColor = isDark ? '#334155' : '#E2E8F0';

    return {
        title: {
            text: title,
            font: { size: 14, color: fontColor }
        },
        paper_bgcolor: bgColor,
        plot_bgcolor: bgColor,
        font: { color: fontColor },
        margin: { t: 50, r: 30, b: 50, l: 60 },
        xaxis: {
            ...options.xaxis,
            gridcolor: gridColor,
            linecolor: gridColor
        },
        yaxis: {
            ...options.yaxis,
            gridcolor: gridColor,
            linecolor: gridColor
        },
        ...options
    };
}

function getPlotlyConfig() {
    return {
        responsive: true,
        displayModeBar: true,
        modeBarButtonsToRemove: ['lasso2d', 'select2d']
    };
}

function formatNumber(num) {
    if (num === null || num === undefined) return '--';
    return num.toLocaleString('en-US', { maximumFractionDigits: 2 });
}

function redrawAllCharts() {
    // Redraw current page charts
    loadPageData(state.currentPage);
}
