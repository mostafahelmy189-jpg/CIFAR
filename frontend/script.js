const uploadBtn = document.getElementById("upload-btn");
const fileInput = document.getElementById("file-input");
const preview = document.getElementById("preview");
const predictBtn = document.getElementById("predict-btn");
const spinner = document.getElementById("spinner");
const results = document.getElementById("results");
const uploadArea = document.getElementById("upload-area");

let selectedFile = null;

// 🖼️ رفع الصورة
uploadBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => {
  selectedFile = e.target.files[0];
  if (selectedFile) {
    const reader = new FileReader();
    reader.onload = () => {
      preview.src = reader.result;
      preview.style.display = "block";
      predictBtn.disabled = false;
    };
    reader.readAsDataURL(selectedFile);
  }
});

// 📦 دعم Drag & Drop
uploadArea.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadArea.style.borderColor = "#007bff";
});

uploadArea.addEventListener("dragleave", () => {
  uploadArea.style.borderColor = "#ccc";
});

uploadArea.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadArea.style.borderColor = "#ccc";
  selectedFile = e.dataTransfer.files[0];
  const reader = new FileReader();
  reader.onload = () => {
    preview.src = reader.result;
    preview.style.display = "block";
    predictBtn.disabled = false;
  };
  reader.readAsDataURL(selectedFile);
});

// 🚀 إرسال الصورة للـ API
predictBtn.addEventListener("click", async () => {
  if (!selectedFile) return alert("من فضلك اختر صورة أولاً!");

  const formData = new FormData();
  formData.append("file", selectedFile);

  spinner.style.display = "block";
  predictBtn.disabled = true;
  results.innerHTML = "";

  try {
    const res = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) throw new Error("حدث خطأ أثناء الاتصال بالسيرفر");

    const data = await res.json();
    showResults(data.predictions);

  } catch (err) {
    alert("❌ " + err.message);
  } finally {
    spinner.style.display = "none";
    predictBtn.disabled = false;
  }
});

// 🧠 عرض النتائج (Top 3)
function showResults(predictions) {
  const sorted = Object.entries(predictions)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);

  results.innerHTML = "<h3>📊 أعلى 3 فئات:</h3>";

  sorted.forEach(([label, prob]) => {
    const percentage = (prob * 100).toFixed(2);
    const div = document.createElement("div");
    div.innerHTML = `
      <div class="result-label">${label} - ${percentage}%</div>
      <div class="result-bar">
        <div class="result-bar-fill" style="width:${percentage}%"></div>
      </div>
    `;
    results.appendChild(div);
  });
}

