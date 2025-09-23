# XAI Logistics Dashboard

A prototype **Explainable AI (XAI) Dashboard** built with **FastAPI**, **Node.js/Express**, and a **Bootstrap/Survey.js frontend**.  
The project demonstrates integration of **ML predictions** (delivery time estimation) with **explainability (SHAP)**, allowing users to visualize both **local and global feature contributions** in a clear dashboard UI. The goal is to explore how AI-based dashboards can be designed so that users fully benefit from transparency, interpretability, and interactive explanations.  

Designed as a proof-of-concept for the [NeuroXAI project](https://www.frankfurt-university.de), the system shows how to combine **ML, XAI, and user feedback collection** into a single workflow relevant for **logistics and mobility**.

[Link to demo](https://github.com/nishta168/xai-logistics-dashboard/blob/main/demo.gif)
---

## Tech Stack  
- **Backend (Control & Data Collection):** Node.js + Express.js  
- **ML Service (Prediction & Explainability):** Python (scikit-learn, SHAP, TensorFlow-ready) served via FastAPI  
- **Frontend (Dashboard):** Bootstrap 5 + Survey.js for interactive feedback collection  
- **Visualization:** Plotly.js for local (instance-level) and global (feature importance) explanations  

## Features  
- **Delivery Time Prediction:** Trained ML model (logistics dataset) predicts delivery duration based on distance, traffic, weather, and time features.  
- **Explainable AI (XAI):** SHAP-based explanations highlight which features influenced the prediction, visualized as local and global plots.  
- **Interactive Dashboard:**  
  - Intuitive **Bootstrap UI** for entering scenario parameters.  
  - **Prediction panel** showing estimated delivery time.  
  - **Explanation plots** (local + global) for transparency.  
  - **Survey integration** (Survey.js) to collect user trust and clarity feedback.  
- **Extensible Architecture:** Modular setup with separate services (`api`, `ml-service`, `dashboard`) for easy extension and research use.  


---

## How to Set Up

### 1. Clone the repository
```bash
git clone https://github.com/nishta168/xai-logistics-dashboard.git
cd xai-logistics-dashboard
```
### 2.Start the ML Service (FastAPI + Python)
Requirements: Python 3.9+
```bash
cd ml-service
python -m venv venv
source venv/bin/activate   # (Linux/Mac)
venv\Scripts\activate      # (Windows PowerShell)

pip install -r requirements.txt
uvicorn app:app --reload --port 8001
```
The ML service is now running on http://localhost:8001.

### 3. Start the API Gateway (Node.js + Express)
Requirements: Node.js 18+
```bash
cd ../api
npm install
node index.js
```


## Screenshots  
<img width="1919" height="846" alt="Screenshot 2025-09-23 123612" src="https://github.com/user-attachments/assets/a4f812c7-fef6-47fa-9b65-3ebdc0f2ac21" />
<img width="1893" height="701" alt="image" src="https://github.com/user-attachments/assets/8602d5a1-ceba-44d1-b4d1-61e5a9744dd7" />
<img width="1109" height="753" alt="image" src="https://github.com/user-attachments/assets/0fadf813-e1f8-4beb-aca5-5b846cef43c0" />


## Status  
This is a **prototype implementation** for research and demonstration purposes. It can be extended with additional datasets, TensorFlow models, and more advanced XAI techniques (e.g., LIME, counterfactuals).  
