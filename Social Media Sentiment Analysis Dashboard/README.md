# 📊 Social Media Sentiment Analysis Dashboard

🚀 An end-to-end Machine Learning and NLP project that analyzes social media text data and classifies sentiment into Positive, Negative, and Neutral categories using TF-IDF and Logistic Regression, with an interactive Streamlit dashboard for visualization.

---

# 📌 Project Overview

Social media platforms generate massive amounts of user feedback daily. Businesses need automated systems to analyze customer opinions, feedback, and emotions efficiently.

This project builds a **complete sentiment analysis pipeline**, including:

- Synthetic social media data generation
- Text cleaning and preprocessing
- Feature extraction using TF-IDF
- Machine Learning model training
- Sentiment prediction
- Interactive Streamlit dashboard
- Visualization of sentiment insights

---

# 🎯 Problem Statement

Manual analysis of thousands of customer comments is:

❌ Time-consuming  
❌ Inefficient  
❌ Error-prone  

This project solves that problem by building an **automated sentiment analysis system** that:

✔ Classifies user opinions  
✔ Detects customer emotions  
✔ Visualizes sentiment insights  
✔ Helps businesses make decisions  

---

# 🏭 Industry Relevance

Sentiment Analysis is widely used by:

- Amazon → Product reviews analysis  
- Flipkart → Customer feedback monitoring  
- Zomato → Restaurant review sentiment  
- Swiggy → Delivery feedback analysis  
- Netflix → User content feedback  
- Banks → Customer complaint detection  
- Startups → Brand reputation tracking  

This project demonstrates skills used in:

✔ Customer Analytics  
✔ Business Intelligence  
✔ NLP Applications  
✔ Product Feedback Systems  

---

# 🛠 Tech Stack

## Programming Language
- Python

## Data Processing
- Pandas
- NumPy

## NLP Libraries
- NLTK
- TF-IDF (Scikit-learn)

## Machine Learning
- Logistic Regression
- Scikit-learn

## Visualization
- Matplotlib
- Seaborn
- Plotly
- WordCloud

## Dashboard
- Streamlit

## Model Storage
- Joblib

---

# 🧠 Machine Learning Workflow
Raw Social Media Text
↓
Text Cleaning
↓
Preprocessing
↓
TF-IDF Feature Extraction
↓
Logistic Regression Model
↓
Sentiment Prediction
↓
Interactive Dashboard
↓
Business Insights

---

# 📂 Project Structure
```text
Social-Media-Sentiment-Analysis-Dashboard/
│
├── main.py
│
├── data/
│ ├── raw/
│ │ └── social_media_data.csv
│ │
│ ├── processed/
│ └── cleaned_data.csv
│
├── src/
│ ├── init.py
│ ├── generate_dataset.py
│ ├── text_cleaning.py
│ ├── data_preprocessing.py
│ ├── feature_engineering.py
│ ├── model_training.py
│ ├── predict.py
│
├── models/
│ ├── sentiment_model.pkl
│ ├── tfidf_vectorizer.pkl
│
├── app/
│ └── streamlit_app.py
│
├── outputs/
│ ├── confusion_matrix.png
│
│
├── requirements.txt
├── README.md

```

---

# ⚙️ Installation Guide
pip install -r requirements.txt

# ▶️ Run the Project
python main.py

streamlit run app/streamlit_app.py

# 📊 Sample Outputs
<img width="600" height="500" alt="confusion_matrix" src="https://github.com/user-attachments/assets/4d2be1e5-45bd-43e2-8420-76796bef8c96" />
<img width="1781" height="597" alt="Dashboard1" src="https://github.com/user-attachments/assets/3428857e-743e-4493-9da9-731af1567987" />
<img width="1545" height="603" alt="Dashboard2" src="https://github.com/user-attachments/assets/cfc7360a-b177-4888-87b5-bcb13efd11cb" />
<img width="1536" height="837" alt="Dashboard3" src="https://github.com/user-attachments/assets/0276f8e2-0af6-4d17-956b-d7805bc3fd16" />




