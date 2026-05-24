const startButton = document.getElementById("startCamera");
const captureButton = document.getElementById("capturePhoto");
const video = document.getElementById("cameraPreview");
const canvas = document.getElementById("captureCanvas");
const placeholder = document.getElementById("cameraPlaceholder");
const cameraForm = document.getElementById("cameraForm");
const cameraInput = document.getElementById("cameraImageInput");
const fileInput = document.getElementById("documentInput");
const selectedFile = document.getElementById("selectedFile");

let activeStream = null;

if (fileInput && selectedFile) {
    fileInput.addEventListener("change", () => {
        selectedFile.textContent = fileInput.files.length ? fileInput.files[0].name : "No file selected";
    });
}

if (startButton) {
    startButton.addEventListener("click", async () => {
        try {
            activeStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "environment" },
                audio: false,
            });
            video.srcObject = activeStream;
            video.classList.add("is-active");
            placeholder.classList.add("d-none");
            captureButton.disabled = false;
        } catch (error) {
            alert("Camera access failed. Please allow camera permission or use image upload.");
        }
    });
}

if (captureButton) {
    captureButton.addEventListener("click", () => {
        if (!activeStream) {
            alert("Please open the camera first.");
            return;
        }

        const width = video.videoWidth || 1280;
        const height = video.videoHeight || 720;
        canvas.width = width;
        canvas.height = height;

        const context = canvas.getContext("2d");
        context.drawImage(video, 0, 0, width, height);
        cameraInput.value = canvas.toDataURL("image/jpeg", 0.92);

        captureButton.disabled = true;
        captureButton.textContent = "Processing...";
        cameraForm.submit();
    });
}
