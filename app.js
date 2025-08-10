const modelURL =
  "https://raw.githubusercontent.com/c2p-cmd/MultiHeadClassification/refs/heads/master/models/CUDA/model_tfjs_layers/model.json";

let model;
let tensor;
const index_to_language = { 0: "Kannada", 1: "English" };

async function loadModel() {
  model = await tf.loadLayersModel(modelURL);
}

async function init() {
  try {
    await loadModel();
    const modelInfo = `
    <h4>Model loaded successfully!</h4>
    <p>Input shape: ${JSON.stringify(
      model.inputs[0].shape
    )}, Output shape Digit: ${JSON.stringify(
      model.outputs[0].shape
    )}, Output shape Language: ${JSON.stringify(model.outputs[1].shape)}</p>
    <p>Total params: ${model.countParams().toLocaleString()}</p>
`;
    document.getElementById("model-status").innerHTML = modelInfo;
  } catch (error) {
    document.getElementById("model-status").innerText =
      "Error loading model.\n" + error;
  }
}

async function makePrediction() {
  if (!model) {
    console.error("Model is not available");
    alert("Model is not available");
    return;
  }
  if (!tensor) {
    console.error("Input tensor is not available");
    alert("Input tensor is not available");
    return;
  }

  try {
    const predictions = await model.predict(tensor);

    // predictions[0] and predictions[1] are Tensors
    const digitTensor = predictions[0];
    const languageTensor = predictions[1];

    const digitIdx = digitTensor.argMax(1).dataSync()[0];
    const languageIdx = languageTensor.argMax(1).dataSync()[0];

    const predictionsNode = document.createElement("div");
    predictionsNode.textContent =
      "Digit Prediction: " + digitIdx + ", Language Prediction: " + index_to_language[languageIdx];
    predictionsContainer.appendChild(predictionsNode);

    // Optionally dispose tensors to free memory
    digitTensor.dispose();
    languageTensor.dispose();
  } catch (error) {
    console.error("Error making predictions:", error);
    const errorNode = document.createElement("div");
    errorNode.classList.add("alert", "alert-danger");
    errorNode.textContent = "Error making predictions: " + error;
    predictionsContainer.appendChild(errorNode);
  }
}

init();
