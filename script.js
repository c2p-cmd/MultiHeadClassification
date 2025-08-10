// Canvas drawing functionality
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
ctx.lineWidth = 16; // Set the thickness (try 8, 12, 16, etc.)
ctx.fillStyle = "white"; // Set the fill color
ctx.fillRect(0, 0, canvas.width, canvas.height); // Fill the canvas with the fill color
const predictionsContainer = document.getElementById("predictions");
const predictBtn = document.getElementById("predict-button");
let drawing = false;

canvas.addEventListener("mousedown", (e) => {
  drawing = true;
  ctx.fillStyle = "black"; // Set the fill color for drawing
  ctx.beginPath();
  ctx.moveTo(e.offsetX, e.offsetY);
});

canvas.addEventListener("mousemove", (e) => {
  if (!drawing) return;
  ctx.lineTo(e.offsetX, e.offsetY);
  ctx.stroke();
});

canvas.addEventListener("mouseup", () => {
  drawing = false;
});

canvas.addEventListener("mouseleave", () => {
  drawing = false;
});

// Clear button functionality
document.getElementById("clear-button").addEventListener("click", () => {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  document.getElementById("preview-image").style.display = "none";
  predictionsContainer.innerHTML = "";
});

// Preview button functionality
document.getElementById("preview-button").addEventListener("click", () => {
  const img = document.getElementById("preview-image");
  img.src = canvas.toDataURL("image/png");
  img.style.display = "block";
  predictionsContainer.innerHTML = ""; // Clear previous output
  tensor = null;

  try {
    // 1. Create a temporary 28x28 canvas and draw the main canvas onto it
    const tmpCanvas = document.createElement("canvas");
    tmpCanvas.width = 28;
    tmpCanvas.height = 28;
    const tmpCtx = tmpCanvas.getContext("2d");
    tmpCtx.drawImage(canvas, 0, 0, 28, 28);

    // 2. Get tensor from resized canvas
    tensor = tf.browser.fromPixels(tmpCanvas, 3); // 3 channels = RGB
    const rawShapeNode = document.createElement("div");
    rawShapeNode.textContent = "\nRaw Input tensor shape: " + tensor.shape;
    predictionsContainer.appendChild(rawShapeNode);

    // Create a download link for the tensor data
    const tensorData = tensor.dataSync();
    const blob = new Blob([JSON.stringify({
        shape: tensor.shape,
        data: Array.from(tensorData)
    })], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const downloadLink = document.createElement('a');
    downloadLink.href = url;
    downloadLink.download = 'tensor-data.json';
    downloadLink.textContent = 'Download Tensor Data';
    downloadLink.classList.add('btn', 'btn-secondary', 'mt-2');
    predictionsContainer.appendChild(downloadLink);

    // 3. Expand dims to [1, 28, 28, 3]
    tensor = tensor.expandDims(0);

    // 4. Normalize to [0, 1]
    tensor = tensor.toFloat().div(tf.scalar(255));

    const expandedShapeNode = document.createElement("div");
    expandedShapeNode.textContent = "\nExpanded Input tensor shape:\n" + tensor.shape;
    predictionsContainer.appendChild(expandedShapeNode);

    // enable the predict button
    predictBtn.disabled = false;
    predictBtn.style.display = "inline-block";
    predictBtn.style.visibility = "visible";
  } catch (error) {
    const errorNode = document.createElement("div");
    errorNode.classList.add("alert", "alert-danger");
    errorNode.textContent = "\nError processing image: " + error;
    predictionsContainer.appendChild(errorNode);
  }
});
