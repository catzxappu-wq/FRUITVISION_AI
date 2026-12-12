// FRUITVISION AI - Image Preview, Live Camera & Processing Indicator

document.addEventListener("DOMContentLoaded", () => {
  const fileInput = document.getElementById("imageInput");
  const previewImg = document.getElementById("imagePreview");
  const previewPlaceholder = document.getElementById("previewPlaceholder");
  const detectForm = document.getElementById("detectForm");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const spinner = document.getElementById("processingSpinner");
  const sourceModeInput = document.getElementById("sourceModeInput");

  // File upload preview
  if (fileInput && previewImg) {
    fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      if (sourceModeInput) sourceModeInput.value = "upload";
      const reader = new FileReader();
      reader.onload = (ev) => {
        previewImg.src = ev.target.result;
        previewImg.classList.remove("d-none");
        if (previewPlaceholder) previewPlaceholder.classList.add("d-none");
      };
      reader.readAsDataURL(file);
    });
  }

  // Show processing spinner on form submit
  if (detectForm && analyzeBtn && spinner) {
    detectForm.addEventListener("submit", () => {
      analyzeBtn.disabled = true;
      spinner.classList.remove("d-none");
    });
  }

  // Live Camera Controls
  const startCamBtn = document.getElementById("startCameraBtn");
  const captureBtn = document.getElementById("captureFrameBtn");
  const stopCamBtn = document.getElementById("stopCameraBtn");
  const videoEl = document.getElementById("cameraStream");
  const canvasEl = document.getElementById("captureCanvas");
  let activeStream = null;

  if (startCamBtn && videoEl) {
    startCamBtn.addEventListener("click", async () => {
      try {
        activeStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
        videoEl.srcObject = activeStream;
        videoEl.classList.remove("d-none");
        captureBtn.classList.remove("d-none");
        stopCamBtn.classList.remove("d-none");
        startCamBtn.classList.add("d-none");
      } catch (err) {
        alert("Unable to access camera: " + err.message);
      }
    });
  }

  if (captureBtn && videoEl && canvasEl && fileInput) {
    captureBtn.addEventListener("click", () => {
      canvasEl.width = videoEl.videoWidth || 640;
      canvasEl.height = videoEl.videoHeight || 480;
      const ctx = canvasEl.getContext("2d");
      ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
      canvasEl.toBlob((blob) => {
        if (!blob) return;
        const capturedFile = new File([blob], "camera_capture.jpg", { type: "image/jpeg" });
        const dt = new DataTransfer();
        dt.items.add(capturedFile);
        fileInput.files = dt.files;
        if (sourceModeInput) sourceModeInput.value = "camera";

        previewImg.src = canvasEl.toDataURL("image/jpeg", 0.92);
        previewImg.classList.remove("d-none");
        if (previewPlaceholder) previewPlaceholder.classList.add("d-none");
      }, "image/jpeg", 0.92);
    });
  }

  if (stopCamBtn && videoEl) {
    stopCamBtn.addEventListener("click", () => {
      if (activeStream) {
        activeStream.getTracks().forEach((t) => t.stop());
        activeStream = null;
      }
      videoEl.classList.add("d-none");
      captureBtn.classList.add("d-none");
      stopCamBtn.classList.add("d-none");
      startCamBtn.classList.remove("d-none");
    });
  }
});
