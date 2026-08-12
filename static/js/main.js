/*
static/js/main.js
Telecom Churn Driver & Persona Profiler JavaScript Module
*/

// Sample Customer Presets
const PRESETS = {
    high_risk: {
        gender: "Female",
        SeniorCitizen: "0",
        Partner: "No",
        Dependents: "No",
        tenure: "1",
        PhoneService: "Yes",
        MultipleLines: "No",
        InternetService: "Fiber optic",
        OnlineSecurity: "No",
        OnlineBackup: "No",
        DeviceProtection: "No",
        TechSupport: "No",
        StreamingTV: "Yes",
        StreamingMovies: "Yes",
        Contract: "Month-to-month",
        PaperlessBilling: "Yes",
        PaymentMethod: "Electronic check",
        MonthlyCharges: "89.85",
        TotalCharges: "89.85"
    },

    low_risk: {
        gender: "Male",
        SeniorCitizen: "0",
        Partner: "Yes",
        Dependents: "Yes",
        tenure: "60",
        PhoneService: "Yes",
        MultipleLines: "Yes",
        InternetService: "DSL",
        OnlineSecurity: "Yes",
        OnlineBackup: "Yes",
        DeviceProtection: "Yes",
        TechSupport: "Yes",
        StreamingTV: "No",
        StreamingMovies: "No",
        Contract: "Two year",
        PaperlessBilling: "No",
        PaymentMethod: "Credit card (automatic)",
        MonthlyCharges: "65.20",
        TotalCharges: "3912.00"
    },

    high_value_at_risk: {
        gender: "Male",
        SeniorCitizen: "1",
        Partner: "Yes",
        Dependents: "No",
        tenure: "24",
        PhoneService: "Yes",
        MultipleLines: "Yes",
        InternetService: "Fiber optic",
        OnlineSecurity: "No",
        OnlineBackup: "Yes",
        DeviceProtection: "No",
        TechSupport: "No",
        StreamingTV: "Yes",
        StreamingMovies: "Yes",
        Contract: "Month-to-month",
        PaperlessBilling: "Yes",
        PaymentMethod: "Electronic check",
        MonthlyCharges: "105.50",
        TotalCharges: "2532.00"
    }
};


// ==========================================
// FILL PRESET
// ==========================================

function fillPreset(presetKey) {

    const data = PRESETS[presetKey];

    if (!data) return;

    for (const key in data) {

        const field = document.querySelector(`[name="${key}"]`);

        if (field) {
            field.value = data[key];
        }
    }
}


// ==========================================
// CLEAR FORM
// ==========================================

function clearForm() {

    const form = document.getElementById("predictForm");

    if (form) {
        form.reset();
    }

    const results = document.getElementById("resultsDashboard");

    if (results) {
        results.style.display = "none";
    }
}


// ==========================================
// TAB SWITCHING
// ==========================================

function switchTab(tabId) {

    const tabs = document.querySelectorAll(".nav-tab");
    const contents = document.querySelectorAll(".tab-content");

    tabs.forEach(tab => {
        tab.classList.remove("active");
    });

    contents.forEach(content => {
        content.classList.remove("active");
    });

    const activeTab = document.querySelector(`[data-tab="${tabId}"]`);
    const activeContent = document.getElementById(`tab-${tabId}`);

    if (activeTab && activeContent) {

        activeTab.classList.add("active");
        activeContent.classList.add("active");
    }
}


// ==========================================
// DOM INITIALIZATION
// ==========================================

document.addEventListener("DOMContentLoaded", () => {


    // ======================================
    // 1. TAB BUTTONS
    // ======================================

    const tabButtons = document.querySelectorAll(".nav-tab");

    tabButtons.forEach(button => {

        button.addEventListener("click", () => {

            const tabId = button.getAttribute("data-tab");

            switchTab(tabId);
        });
    });


    // ======================================
    // 2. PRESET BUTTONS
    // ======================================

    const presetButtons = document.querySelectorAll("[data-preset]");

    presetButtons.forEach(button => {

        button.addEventListener("click", (event) => {

            event.preventDefault();

            const presetKey = button.getAttribute("data-preset");

            if (presetKey === "clear") {
                clearForm();
            } else {
                fillPreset(presetKey);
            }
        });
    });


    // ======================================
    // 3. SINGLE CUSTOMER FORM
    // ======================================

    const form = document.getElementById("predictForm");

    if (form) {

        form.addEventListener("submit", () => {

            const submitBtn = document.getElementById("submitBtn");

            if (submitBtn) {

                submitBtn.disabled = true;

                submitBtn.innerHTML =
                    "Analyzing Churn Drivers...";
            }
        });
    }


    // ======================================
    // 4. BATCH CSV UPLOAD
    // ======================================

    const batchForm = document.getElementById("batchForm");

    const csvFileInput =
        document.getElementById("csvFileInput");

    const uploadZone =
        document.getElementById("uploadZone");

    const fileSelectedName =
        document.getElementById("fileSelectedName");


    // Click upload box
    if (uploadZone && csvFileInput) {

        uploadZone.addEventListener("click", () => {

            csvFileInput.click();

        });


        // File selected
        csvFileInput.addEventListener("change", () => {

            if (csvFileInput.files.length > 0) {

                fileSelectedName.textContent =
                    `Selected: ${csvFileInput.files[0].name}`;

            }

        });


        // Drag enter / over
        ["dragenter", "dragover"].forEach(eventName => {

            uploadZone.addEventListener(eventName, (event) => {

                event.preventDefault();

                uploadZone.classList.add("dragover");

            });

        });


        // Drag leave / drop
        ["dragleave", "drop"].forEach(eventName => {

            uploadZone.addEventListener(eventName, (event) => {

                event.preventDefault();

                uploadZone.classList.remove("dragover");

            });

        });


        // Drop file
        uploadZone.addEventListener("drop", (event) => {

            if (event.dataTransfer.files.length > 0) {

                csvFileInput.files =
                    event.dataTransfer.files;

                fileSelectedName.textContent =
                    `Selected: ${event.dataTransfer.files[0].name}`;

            }

        });

    }


    // ======================================
    // 5. BATCH FORM SUBMISSION
    // ======================================

    if (batchForm) {

        batchForm.addEventListener("submit", (event) => {

            // IMPORTANT:
            // We intentionally DO NOT call event.preventDefault().
            // Flask needs to receive the POST request.

            const batchBtn =
                document.getElementById("batchSubmitBtn");

            if (batchBtn) {

                batchBtn.disabled = true;

                batchBtn.innerHTML =
                    "Processing Bulk CSV & Computing Persona Drivers...";

            }

        });

    }


    // ======================================
    // 6. SHOW RESULTS AFTER FLASK RESPONSE
    // ======================================

    const results =
        document.getElementById("resultsDashboard");

    if (results) {

        switchTab("profiler");

        setTimeout(() => {

            results.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });

        }, 100);

    }


    const batchResults =
        document.getElementById("batchResultsDashboard");

    if (batchResults) {

        switchTab("batch");

        setTimeout(() => {

            batchResults.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });

        }, 100);

    }

});