function makeLineChart(ctx, labels, data, color) {
    return new Chart(ctx, {
        type: "line",
        data: {
            labels: labels,
            datasets: [{
                label: "Price",
                data: data,
                borderColor: color,
                borderWidth: 2
            }]
        }
    });
}
