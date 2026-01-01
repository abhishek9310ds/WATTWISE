let modelTrained = false, latestForecast = [];

document.addEventListener("DOMContentLoaded", () => {
    document.getElementById('clickUpload').onclick = () =>
        document.getElementById('fileInput').click();
    document.getElementById('fileInput').onchange = handleFileUpload;
    document.getElementById('generateForecastBtn').onclick = generateForecast;
    document.getElementById('themeToggle').onclick = toggleTheme;
    if (localStorage.getItem('theme') === 'dark')
        document.body.classList.add('dark-mode');
    loadTimeSeriesChart();
    loadUsageBarChart();
});

async function handleFileUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);
    try {
        const response = await fetch('/upload', { method: 'POST', body: formData });
        const data = await response.json();
        if (response.ok) {
            modelTrained = true;
            document.getElementById('uploadStatus').innerHTML = `
                <div class="success-message">
                    ✓ Model trained with ${data.samples} samples
                    <br><small>${data.date_range}</small>
                </div>
            `;
            loadTips();
            loadTimeSeriesChart();
            loadUsageBarChart();
        } else {
            document.getElementById('uploadStatus').innerHTML = `<div class="error-message">✗ ${data.error}</div>`;
        }
    } catch {
        document.getElementById('uploadStatus').innerHTML = `<div class="error-message">✗ Upload failed</div>`;
    }
}

async function generateForecast() {
    if (!modelTrained) return alert('Upload and train model first');
    const days = document.getElementById('forecastDays').value;
    try {
        const response = await fetch('/forecast', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ days: parseInt(days) })
        });
        const data = await response.json();
        if (response.ok) {
            latestForecast = data.predictions;
            plotForecast(latestForecast, parseInt(days));
            displayWasteAlerts(data.waste_alerts);
            loadExplanation();
            loadComparisonGraph();
        } else {
            alert('Error: ' + data.error);
        }
    } catch {
        alert('Forecast generation failed');
    }
}

function plotForecast(predictions, days) {
    Plotly.newPlot('forecastChart', [{
        x: Array.from({length: days}, (_, i) => `Day ${i+1}`),
        y: predictions,
        mode: 'lines+markers',
        name: 'Predicted',
        line: { color: '#00a884', width: 3 }, fill: 'tozeroy'
    }], {
        title: `${days}-Day Energy Forecast`,
        xaxis: { title: 'Days' }, yaxis: { title: 'Consumption (kWh)' },
        hovermode: 'x unified', template: 'plotly_white',
        plot_bgcolor: 'rgba(0,0,0,0)', paper_bgcolor: 'rgba(255,255,255,0)'
    }, {responsive: true});
}

function displayWasteAlerts(alerts) {
    document.getElementById('wasteAlerts').innerHTML =
        (!alerts || alerts.length === 0)
        ? '<p style="color:#00a884;">✓ No high consumption detected</p>'
        : alerts.map(a =>
            `<div class="alert"><strong>${a.day}:</strong> ${a.consumption} kWh<br><small>${a.recommendation}</small></div>`
        ).join('');
}

async function loadExplanation() {
    try {
        const response = await fetch('/explain');
        const data = await response.json();
        if (data.features && data.features.length > 0)
            Plotly.newPlot('explanationChart', [{
                x: data.importance, y: data.features, type: 'bar',
                orientation: 'h', marker: { color: '#00a884' }
            }], { title: 'Feature Importance', xaxis: { title: 'Importance' } }, {responsive: true});
        document.getElementById('explanationText').textContent = data.interpretation || '';
    } catch {}
}

async function loadTips() {
    try {
        const response = await fetch('/tips');
        const tips = await response.json();
        document.getElementById('tipsGrid').innerHTML = tips.map(tip =>
            `<div class="tip-card"><h4>${tip.title}</h4><p>${tip.description}</p></div>`
        ).join('');
    } catch {}
}

// Time series all history
async function loadTimeSeriesChart() {
    const response = await fetch('/all_history');
    const data = await response.json();
    if (data.timestamps.length && data.consumption.length)
        Plotly.newPlot('timeSeriesChart', [{
            x: data.timestamps, y: data.consumption,
            mode: 'lines+markers', name: 'Consumption', line: { color: '#0066b3', width: 2 }
        }], {
            title: 'Full Time Series Analysis',
            xaxis: { title: 'Timestamp' }, yaxis: { title: 'Consumption (kWh)' },
            template: 'plotly_white', plot_bgcolor: 'rgba(0,0,0,0)', paper_bgcolor: 'rgba(255,255,255,0)'
        }, {responsive: true});
}

// Always plot latest forecast
async function loadComparisonGraph() {
    const response = await fetch('/history');
    const data = await response.json();
    let preds = latestForecast;
    if (!Array.isArray(preds) || preds.length === 0) preds = data.forecast || [];
    if (data.timestamps.length)
        Plotly.newPlot('comparisonChart', [
            { x: data.timestamps, y: data.consumption, mode: 'lines+markers', name: 'Actual (History)', line: { color: '#0066b3', width: 2 } },
            { x: Array.from({length: preds.length}, (_, i) => `F+${i+1}`), y: preds, mode: 'lines+markers', name: 'Forecast', line: { color: '#00a884', width: 3, dash: 'dot' } }
        ], {
            title: 'Recent 30 Actual vs Future Forecast',
            xaxis: { title: 'Timestamp/Future' }, yaxis: { title: 'Consumption (kWh)' },
            template: 'plotly_white', plot_bgcolor: 'rgba(0,0,0,0)', paper_bgcolor: 'rgba(255,255,255,0)'
        }, {responsive: true});
}

async function loadUsageBarChart() {
    const response = await fetch('/usage_bar');
    const data = await response.json();
    if (data.labels.length && data.vals.length)
        Plotly.newPlot('usageBarChart', [{
            x: data.labels,
            y: data.vals,
            type: 'bar',
            marker: { color: '#0066b3' }
        }], {
            title: 'Average Hourly Usage',
            xaxis: { title: 'Hour of Day' },
            yaxis: { title: 'Average Consumption (kWh)' },
            template: 'plotly_white',
            plot_bgcolor: 'rgba(0,0,0,0)', paper_bgcolor: 'rgba(255,255,255,0)'
        }, {responsive: true});
}

function toggleTheme() {
    document.body.classList.toggle('dark-mode');
    localStorage.setItem('theme', document.body.classList.contains('dark-mode') ? 'dark' : 'light');
}
