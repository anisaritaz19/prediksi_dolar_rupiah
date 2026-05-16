// Loading indicator
function showLoading() {
    document.getElementById('loading').style.display = 'block';
}

function hideLoading() {
    document.getElementById('loading').style.display = 'none';
}

// Form validation
function validateForm() {
    let inputs = document.querySelectorAll('input[type="number"]');
    for (let input of inputs) {
        if (input.value === '') {
            alert('Semua field harus diisi!');
            return false;
        }
    }
    return true;
}

// Format currency
function formatCurrency(value) {
    return new Intl.NumberFormat('id-ID', {
        style: 'currency',
        currency: 'IDR',
        minimumFractionDigits: 0
    }).format(value);
}