document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const statePlaceholder = document.getElementById('state-placeholder');
    const stateLoading = document.getElementById('state-loading');
    const stateResult = document.getElementById('state-result');
    const stateError = document.getElementById('state-error');
    
    const recommendedCrop = document.getElementById('recommended-crop');
    const confidencePercentage = document.getElementById('confidence-percentage');
    const farmingTip = document.getElementById('farming-tip');
    const errorMessage = document.getElementById('error-message');
    const historyTableBody = document.getElementById('history-table-body');

    // Fetch and populate prediction history
    const loadHistory = async () => {
        try {
            const response = await fetch('/history');
            const res = await response.json();
            
            if (response.ok && res.success && res.history.length > 0) {
                historyTableBody.innerHTML = '';
                res.history.forEach(item => {
                    const row = document.createElement('tr');
                    row.innerHTML = `
                        <td>${item.timestamp}</td>
                        <td>${item.N}</td>
                        <td>${item.P}</td>
                        <td>${item.K}</td>
                        <td>${item.temperature.toFixed(1)}</td>
                        <td>${item.humidity.toFixed(1)}</td>
                        <td>${item.ph.toFixed(1)}</td>
                        <td>${item.rainfall.toFixed(1)}</td>
                        <td><span class="badge bg-success-glow text-success px-2 py-1">${item.crop}</span></td>
                        <td class="fw-bold">${item.confidence}%</td>
                    `;
                    historyTableBody.appendChild(row);
                });
            }
        } catch (err) {
            console.error("Failed to load prediction history: ", err);
        }
    };

    // Load history log on startup
    loadHistory();

    // Reload history logs when tab is clicked
    const historyTab = document.getElementById('history-tab');
    if (historyTab) {
        historyTab.addEventListener('click', loadHistory);
    }

    // Form Submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // Perform manual HTML5 Validation checks
        if (!form.checkValidity()) {
            e.stopPropagation();
            form.classList.add('was-validated');
            return;
        }

        // Gather variables
        const payload = {
            N: parseFloat(document.getElementById('N').value),
            P: parseFloat(document.getElementById('P').value),
            K: parseFloat(document.getElementById('K').value),
            temperature: parseFloat(document.getElementById('temperature').value),
            humidity: parseFloat(document.getElementById('humidity').value),
            ph: parseFloat(document.getElementById('ph').value),
            rainfall: parseFloat(document.getElementById('rainfall').value)
        };

        // UI Transition to Loading State
        statePlaceholder.classList.add('d-none');
        stateResult.classList.add('d-none');
        stateError.classList.add('d-none');
        stateLoading.classList.remove('d-none');

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });

            const res = await response.json();
            
            // Wait slightly for smooth transition feel
            setTimeout(() => {
                stateLoading.classList.add('d-none');
                
                if (response.ok && res.success) {
                    // Update content
                    recommendedCrop.innerText = res.crop;
                    confidencePercentage.innerText = `${res.confidence}%`;
                    farmingTip.innerText = res.tip;
                    
                    // Display success state
                    stateResult.classList.remove('d-none');
                    
                    // Refresh history log in background
                    loadHistory();
                } else {
                    // Display error state
                    errorMessage.innerText = res.error || "A backend server error occurred.";
                    stateError.classList.remove('d-none');
                }
            }, 600);

        } catch (err) {
            stateLoading.classList.add('d-none');
            errorMessage.innerText = `Inference Connection Failed: ${err.message}`;
            stateError.classList.remove('d-none');
        }
    });
});
