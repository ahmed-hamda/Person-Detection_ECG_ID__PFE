# Person Detection — ECG ID (PFE)
**Deep Learning · Keras/TensorFlow · Flask API · React Dashboard**

This repository contains:
- a **Flask backend** that runs **classification** using a **Keras/TensorFlow model**
- a **React frontend dashboard** located in `dashboardpfe/`

---

## Screenshots

### Dashboard
<img src="Demo/dashboard.png" alt="Dashboard" width="850"/>

### Upload ECG Signal (CSV)
<img src="Demo/enter%20signal.png" alt="Enter signal" width="850"/>

### Prediction Result
<img src="Demo/prediction%20result.png" alt="Prediction result" width="850"/>

---

## Project Structure

```

PFE_SITE/
│
├── app.py
├── model.py
├── requirements.txt
├── trained_model_weights.weights.h5
├── uploaded_file.csv
│
├── dashboardpfe/          # React frontend
│   ├── package.json
│   ├── package-lock.json
│   └── ...
│
└── Demo/                  # README screenshots
├── dashboard.png
├── enter signal.png
└── prediction result.png

````

---

## Prerequisites
- **Python 3.8+**
- **Node.js + npm**
- Windows: **PowerShell** recommended

---

## Backend Setup (Flask) — PowerShell

Go to the root folder of the project:

```powershell
cd "C:\Users\USER\Desktop\pfe_site"
````

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install --upgrade pip
pip install -r .\requirements.txt
```

> Note: If you want CPU-only TensorFlow, install `tensorflow-cpu` instead of `tensorflow`.

---

## Run Backend

Make sure `trained_model_weights.weights.h5` is in the project root, then:

```powershell
cd "C:\Users\USER\Desktop\pfe_site"
.\.venv\Scripts\Activate.ps1
python .\app.py
```

Backend default URL:

* `http://127.0.0.1:5000`

---

## Frontend Setup (React)

Open a second PowerShell terminal:

```powershell
cd "C:\Users\USER\Desktop\pfe_site\dashboardpfe"
npm install
npm start
```

Frontend default URL:

* `http://localhost:3000`

The frontend uses the proxy configured to reach:

* `http://localhost:5000`

---

## Backend API

### `POST /upload`

Uploads a CSV file via `multipart/form-data` (field name: `file`).
The backend saves it as `uploaded_file.csv`, runs prediction, then returns:

```json
{ "result": <int>, "confidence": <float> }
```

PowerShell curl example:

```powershell
curl -X POST -F "file=@C:\path\to\your_file.csv" http://localhost:5000/upload
```