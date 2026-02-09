# 🛍️ Customer Segmenter AI (K-Means Clustering)

A premium, high-contrast Streamlit dashboard designed to identify customer personas and spending patterns using machine learning.

![App Screenshot](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine--Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

## ✨ Features
- **High-Contrast Theme**: Designed with a bold Black, Red, and White aesthetic for maximum visibility.
- **K-Means Clustering**: Leverages a pre-trained unsupervised learning model to segment customers into 5 distinct groups.
- **Dynamic Interaction**: Input customer Annual Income and Spending Score to see instant classification.
- **Advanced Visualization**: A scatter plot that dynamically highlights the current customer against the rest of the market.

## 🧠 Customer Personas Identified
1. **Mid-Range / Average**: Moderate income and moderate spending.
2. **Target / Power Spenders**: High income, high spending.
3. **High-Spenders / Impulsive**: Low income, high spending.
4. **Conservative / Savers**: High income, low spending.
5. **Budget Conscious**: Low income, low spending.

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/prithivirj4706/Kmeans.git
cd Kmeans
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the App
```bash
streamlit run app.py
```

## 📂 Project Structure
- `app.py`: The main Streamlit dashboard.
- `requirements.txt`: Project dependencies.
- `Mall_Customers.csv`: Dataset used for clustering.
- `kmeans.pkl`: Trained K-Means model.
- `scaler.pkl`: StandardScaler used for data normalization.
- `Untitled7.ipynb`: Jupyter notebook containing the training logic and EDA.

---
Developed with ❤️ for Data-Driven Decision Making.
