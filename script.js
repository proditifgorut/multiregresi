// Inisialisasi input fields
document.addEventListener('DOMContentLoaded', function() {
    updateInputFields();
});

function updateInputFields() {
    const numVars = parseInt(document.getElementById('numVariables').value);
    const container = document.getElementById('variableInputs');
    container.innerHTML = '';
    
    for (let i = 1; i <= numVars; i++) {
        const div = document.createElement('div');
        div.className = 'input-group';
        div.innerHTML = `
            <label>X${i} (Variabel Independen ${i}):</label>
            <input type="text" id="x${i}Values" placeholder="Contoh: 1, 2, 3, 4, 5">
            <small>Pisahkan dengan koma</small>
        `;
        container.appendChild(div);
    }
}

function useExample() {
    document.getElementById('numVariables').value = 2;
    updateInputFields();
    
    // Contoh data: Prediksi harga rumah berdasarkan luas dan jumlah kamar
    document.getElementById('x1Values').value = '50, 60, 70, 80, 90';
    document.getElementById('x2Values').value = '2, 2, 3, 3, 4';
    document.getElementById('yValues').value = '100, 120, 140, 160, 180';
}

function parseInput(input) {
    return input.split(',').map(x => parseFloat(x.trim())).filter(x => !isNaN(x));
}

function calculate() {
    try {
        const numVars = parseInt(document.getElementById('numVariables').value);
        const yValues = parseInput(document.getElementById('yValues').value);
        const n = yValues.length;
        
        if (n < 2) {
            alert('Minimal 2 data diperlukan!');
            return;
        }
        
        // Ambil semua variabel X
        const xArrays = [];
        for (let i = 1; i <= numVars; i++) {
            const xInput = document.getElementById(`x${i}Values`);
            if (!xInput) {
                alert(`Input X${i} tidak ditemukan!`);
                return;
            }
            const xVals = parseInput(xInput.value);
            if (xVals.length !== n) {
                alert(`Jumlah data X${i} harus sama dengan Y (${n} data)!`);
                return;
            }
            xArrays.push(xVals);
        }
        
        // Langkah 1: Tampilkan tabel data
        displayDataTable(xArrays, yValues);
        
        // Langkah 2: Buat matriks X (dengan kolom intercept)
        const X = createMatrixX(xArrays, n);
        displayMatrix('matrixX', X, 'Matriks X');
        
        // Langkah 3: Buat matriks Y
        const Y = yValues.map(y => [y]);
        displayMatrix('matrixY', Y, 'Matriks Y');
        
        // Langkah 4: Transpose X
        const XT = transpose(X);
        displayMatrix('matrixXT', XT, 'X<sup>T</sup>');
        
        // Langkah 5: X^T * X
        const XTX = multiplyMatrices(XT, X);
        displayMatrix('matrixXTX', XTX, 'X<sup>T</sup>X');
        
        // Langkah 6: (X^T * X)^-1
        const XTXInv = inverseMatrix(XTX);
        displayMatrix('matrixInverse', XTXInv, '(X<sup>T</sup>X)<sup>-1</sup>');
        
        // Langkah 7: X^T * Y
        const XTY = multiplyMatrices(XT, Y);
        displayMatrix('matrixXTY', XTY, 'X<sup>T</sup>Y');
        
        // Langkah 8: B = (X^T * X)^-1 * X^T * Y
        const B = multiplyMatrices(XTXInv, XTY);
        displayCoefficients(B, numVars);
        
        // Langkah 9 & 10: R² dan Adjusted R²
        calculateRSquared(X, Y, B, n, numVars);
        
        // Tampilkan persamaan
        displayEquation(B, numVars);
        
        // Setup prediksi
        setupPrediction(numVars);
        
        // Tampilkan hasil
        document.getElementById('results').style.display = 'block';
        document.getElementById('results').scrollIntoView({ behavior: 'smooth' });
        
    } catch (error) {
        alert('Error: ' + error.message);
        console.error(error);
    }
}

function createMatrixX(xArrays, n) {
    const X = [];
    for (let i = 0; i < n; i++) {
        const row = [1]; // Intercept
        for (let j = 0; j < xArrays.length; j++) {
            row.push(xArrays[j][i]);
        }
        X.push(row);
    }
    return X;
}

function transpose(matrix) {
    const rows = matrix.length;
    const cols = matrix[0].length;
    const result = [];
    
    for (let j = 0; j < cols; j++) {
        const row = [];
        for (let i = 0; i < rows; i++) {
            row.push(matrix[i][j]);
        }
        result.push(row);
    }
    return result;
}

function multiplyMatrices(A, B) {
    const rowsA = A.length;
    const colsA = A[0].length;
    const colsB = B[0].length;
    const result = [];
    
    for (let i = 0; i < rowsA; i++) {
        const row = [];
        for (let j = 0; j < colsB; j++) {
            let sum = 0;
            for (let k = 0; k < colsA; k++) {
                sum += A[i][k] * B[k][j];
            }
            row.push(sum);
        }
        result.push(row);
    }
    return result;
}

function inverseMatrix(matrix) {
    const n = matrix.length;
    const augmented = matrix.map((row, i) => {
        const newRow = [...row];
        for (let j = 0; j < n; j++) {
            newRow.push(i === j ? 1 : 0);
        }
        return newRow;
    });
    
    // Gauss-Jordan elimination
    for (let i = 0; i < n; i++) {
        let maxRow = i;
        for (let k = i + 1; k < n; k++) {
            if (Math.abs(augmented[k][i]) > Math.abs(augmented[maxRow][i])) {
                maxRow = k;
            }
        }
        [augmented[i], augmented[maxRow]] = [augmented[maxRow], augmented[i]];
        
        const pivot = augmented[i][i];
        if (Math.abs(pivot) < 1e-10) {
            throw new Error('Matriks singular, tidak dapat diinvers');
        }
        
        for (let j = 0; j < 2 * n; j++) {
            augmented[i][j] /= pivot;
        }
        
        for (let k = 0; k < n; k++) {
            if (k !== i) {
                const factor = augmented[k][i];
                for (let j = 0; j < 2 * n; j++) {
                    augmented[k][j] -= factor * augmented[i][j];
                }
            }
        }
    }
    
    return augmented.map(row => row.slice(n));
}

function displayDataTable(xArrays, yValues) {
    const n = yValues.length;
    let html = '<table><thead><tr><th>No</th>';
    
    for (let i = 0; i < xArrays.length; i++) {
        html += `<th>X${i + 1}</th>`;
    }
    html += '<th>Y</th></tr></thead><tbody>';
    
    for (let i = 0; i < n; i++) {
        html += `<tr><td>${i + 1}</td>`;
        for (let j = 0; j < xArrays.length; j++) {
            html += `<td>${xArrays[j][i]}</td>`;
        }
        html += `<td>${yValues[i]}</td></tr>`;
    }
    
    html += '</tbody></table>';
    document.getElementById('dataTable').innerHTML = html;
}

function displayMatrix(elementId, matrix, title) {
    let html = `<div class="calculation"><strong>${title}:</strong><div class="matrix">`;
    
    matrix.forEach(row => {
        html += '<div class="matrix-row">';
        row.forEach(cell => {
            html += `<div class="matrix-cell">${cell.toFixed(4)}</div>`;
        });
        html += '</div>';
    });
    
    html += '</div></div>';
    document.getElementById(elementId).innerHTML = html;
}

function displayCoefficients(B, numVars) {
    let html = '<div class="calculation">';
    html += '<p><strong>Koefisien Regresi:</strong></p>';
    html += `<p>b₀ (Intercept) = <span class="highlight">${B[0][0].toFixed(4)}</span></p>`;
    
    for (let i = 1; i <= numVars; i++) {
        html += `<p>b${i} (Koefisien X${i}) = <span class="highlight">${B[i][0].toFixed(4)}</span></p>`;
    }
    html += '</div>';
    
    document.getElementById('coefficients').innerHTML = html;
}

function displayEquation(B, numVars) {
    let equation = `Y = ${B[0][0].toFixed(4)}`;
    
    for (let i = 1; i <= numVars; i++) {
        const coef = B[i][0];
        const sign = coef >= 0 ? '+' : '';
        equation += ` ${sign} ${coef.toFixed(4)}X${i}`;
    }
    
    document.getElementById('equation').innerHTML = equation;
}

function calculateRSquared(X, Y, B, n, numVars) {
    // Hitung Y prediksi
    const YPred = multiplyMatrices(X, B);
    
    // Hitung mean Y
    const meanY = Y.reduce((sum, val) => sum + val[0], 0) / n;
    
    // SST (Total Sum of Squares)
    const SST = Y.reduce((sum, val) => sum + Math.pow(val[0] - meanY, 2), 0);
    
    // SSR (Regression Sum of Squares)
    const SSR = YPred.reduce((sum, val, i) => sum + Math.pow(val[0] - meanY, 2), 0);
    
    // SSE (Error Sum of Squares)
    const SSE = Y.reduce((sum, val, i) => sum + Math.pow(val[0] - YPred[i][0], 2), 0);
    
    // R²
    const rSquared = SSR / SST;
    
    let html = '<div class="calculation">';
    html += `<p><strong>Mean Y:</strong> ȳ = ${meanY.toFixed(4)}</p>`;
    html += `<p><strong>SST (Total Sum of Squares):</strong> Σ(Y - ȳ)² = ${SST.toFixed(4)}</p>`;
    html += `<p><strong>SSR (Regression Sum of Squares):</strong> Σ(Ŷ - ȳ)² = ${SSR.toFixed(4)}</p>`;
    html += `<p><strong>SSE (Error Sum of Squares):</strong> Σ(Y - Ŷ)² = ${SSE.toFixed(4)}</p>`;
    html += `<p><strong>R² = SSR / SST = ${rSquared.toFixed(4)}</strong></p>`;
    html += `<p>Artinya: <span class="highlight">${(rSquared * 100).toFixed(2)}%</span> variasi Y dapat dijelaskan oleh model</p>`;
    html += '</div>';
    
    document.getElementById('rSquared').innerHTML = html;
    
    // Adjusted R²
    const adjustedR2 = 1 - ((1 - rSquared) * (n - 1) / (n - numVars - 1));
    
    let adjHtml = '<div class="calculation">';
    adjHtml += '<div class="formula">';
    adjHtml += 'Adjusted R² = 1 - [(1 - R²) × (n - 1) / (n - k - 1)]';
    adjHtml += '</div>';
    adjHtml += `<p>Adjusted R² = 1 - [(1 - ${rSquared.toFixed(4)}) × (${n} - 1) / (${n} - ${numVars} - 1)]</p>`;
    adjHtml += `<p><strong>Adjusted R² = <span class="highlight">${adjustedR2.toFixed(4)}</span></strong></p>`;
    adjHtml += '<p>Adjusted R² memperhitungkan jumlah variabel independen dalam model</p>';
    adjHtml += '</div>';
    
    document.getElementById('adjustedR2').innerHTML = adjHtml;
}

function setupPrediction(numVars) {
    let html = '';
    for (let i = 1; i <= numVars; i++) {
        html += `
            <div class="input-group">
                <label>Nilai X${i}:</label>
                <input type="number" id="predictX${i}" placeholder="Masukkan nilai X${i}">
            </div>
        `;
    }
    document.getElementById('predictionInputs').innerHTML = html;
}

function predict() {
    try {
        const numVars = parseInt(document.getElementById('numVariables').value);
        const yValues = parseInput(document.getElementById('yValues').value);
        const n = yValues.length;
        
        const xArrays = [];
        for (let i = 1; i <= numVars; i++) {
            const xVals = parseInput(document.getElementById(`x${i}Values`).value);
            xArrays.push(xVals);
        }
        
        const X = createMatrixX(xArrays, n);
        const Y = yValues.map(y => [y]);
        const XT = transpose(X);
        const XTX = multiplyMatrices(XT, X);
        const XTXInv = inverseMatrix(XTX);
        const XTY = multiplyMatrices(XT, Y);
        const B = multiplyMatrices(XTXInv, XTY);
        
        // Ambil nilai input untuk prediksi
        const predictValues = [1]; // Intercept
        for (let i = 1; i <= numVars; i++) {
            const val = parseFloat(document.getElementById(`predictX${i}`).value);
            if (isNaN(val)) {
                alert(`Masukkan nilai X${i} yang valid!`);
                return;
            }
            predictValues.push(val);
        }
        
        // Hitung prediksi
        let prediction = B[0][0];
        let equation = `Y = ${B[0][0].toFixed(4)}`;
        
        for (let i = 1; i <= numVars; i++) {
            prediction += B[i][0] * predictValues[i];
            const sign = B[i][0] >= 0 ? '+' : '';
            equation += ` ${sign} ${B[i][0].toFixed(4)} × ${predictValues[i]}`;
        }
        
        let html = '<div class="calculation">';
        html += '<p><strong>Perhitungan:</strong></p>';
        html += `<p>${equation}</p>`;
        html += `<p><strong>Hasil Prediksi: Y = <span class="highlight">${prediction.toFixed(4)}</span></strong></p>`;
        html += '</div>';
        
        document.getElementById('predictionResult').innerHTML = html;
        
    } catch (error) {
        alert('Error: ' + error.message);
    }
}
