😊 Human Emotion Detection using BiLSTM :

An end-to-end Natural Language Processing (NLP) project that detects human emotions from text using a BiLSTM-based Deep Learning model, deployed as an interactive Streamlit web application.

🚀 Live Demo :

🔗 Live App: <[Live Demo](https://mrinmoy-humanemotion-detection-using-bilstm.streamlit.app/)>
📂 GitHub Repo: <[github-repo](https://github.com/MrinmoyNanda45/Human_Emotion-Detection-Using-BiLSTM/)>

📌 Problem Statement :

-Understanding human emotions from text is critical for applications like:

-Customer feedback analysis

-Mental health monitoring

-Chatbots & conversational AI

-Traditional models struggle to capture context and semantic meaning, which are essential for accurate emotion detection.

🎯 Objective :

-Build a multi-class emotion classification system

-Compare Traditional ML (Linear SVM) vs Deep Learning (BiLSTM)

-Handle class imbalance and noisy text data

-Deploy a real-time, production-ready application

📊 Dataset Overview :

-Text-based dataset with labeled emotions

Each sample contains:

-Comment/Text

-Emotion label

Target classes:

Anger 😠, Joy 😊, Sadness 😢, Fear 😨, Love ❤️, Surprise 😲

🛠️ Tech Stack :

Languages & Libraries - Python (NumPy, Pandas, Scikit-learn, TensorFlow / Keras)

NLP & Modeling - Tokenization & Padding, TF-IDF (for baseline model), BiLSTM (sequence modeling)

Deployment - Streamlit, Streamlit Cloud

🧠 Methodology :

Data Preprocessing, Text cleaning, Tokenization, Sequence padding

Model Building
Baseline: Linear SVM with TF-IDF

Deep Learning: BiLSTM using Keras

Handling Imbalance, Stratified data splitting, Class weighting, Focal loss, 

Regularization, Dropout layers, Early stopping, Evaluation, Precision, Recall, F1-score, Macro-F1 for balanced assessment, 

Deployment, Model serialization (.keras, .pkl), Streamlit UI for real-time prediction

📈 Results :

✅ Macro F1-score: 83%

✅ Minority Class Recall: 0.86

Balanced performance across all emotion categories

📌 Linear SVM performed strongly, but BiLSTM was selected for its contextual understanding capability.

✨ Key Features :

-Real-time emotion prediction from user input

-Context-aware classification using BiLSTM

-Handles imbalanced data effectively

-Clean and interactive Streamlit UI

-Fully deployable ML pipeline

🌍 Real-World Applications :

-Customer sentiment analysis

-Mental health monitoring systems

-Social media analytics

-Emotion-aware chatbots

-HR feedback analysis

⚠️ Challenges & Solutions :

For Imbalanced dataset we used class weighting & macro-F1 evaluation.

For Emotion overlap we used BiLSTM for contextual understanding

To control Overfitting we applied dropout & early stopping

And for Noisy text we built robust preprocessing pipeline

📂 Project Structure : 

Emotion_Detection_Using_DL/
│
├── app.py
├── bilstm_emotion_model.keras
├── tokenizer.pkl
├── label_encoder.pkl
├── max_len.pkl
├── requirements.txt
├── runtime.txt
└── README.md
▶️ How to Run Locally
1️⃣ Clone the repository
git clone <your-github-link>
cd Emotion_Detection_Using_DL
2️⃣ Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
3️⃣ Install dependencies
pip install -r requirements.txt
4️⃣ Run the app
streamlit run app.py
☁️ Deployment

This project is deployed on Streamlit Cloud.

Steps followed:

Pushed code to GitHub

Added requirements.txt and runtime.txt

Configured Streamlit Cloud deployment

🧠 Key Learnings :

-Importance of handling class imbalance

-Sequence models outperform traditional methods in NLP tasks

-Evaluation metrics like macro-F1 are crucial

-Deployment requires careful environment management

-Debugging is a key ML engineering skill

🚀 Future Improvements :

-Transformer-based models (BERT / DistilBERT)

-Emotion intensity scoring

-Multi-label emotion classification

-Explainable AI (model interpretability)

🤝 Connect With Me :

LinkedIn: <[LinkedIn](https://www.linkedin.com/in/mrinmoynanda/)>

GitHub: <[GitHub](https://github.com/MrinmoyNanda45)>

⭐ If you found this project useful

Give it a ⭐ on GitHub and feel free to connect!

🏁 Final Note

“This project reflects not just model building, but the ability to deliver a complete, real-world ML solution.”
