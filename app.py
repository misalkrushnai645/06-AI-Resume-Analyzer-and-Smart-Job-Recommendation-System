import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# -------------------------------
# Load Saved Files
# -------------------------------
model = joblib.load("job_role_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")
job_roles = pd.read_csv("datasets/job_roles.csv")

# -------------------------------
# Application Title
# -------------------------------
st.title("📄 AI Resume Analyzer and Smart Job Recommendation System")

st.markdown("""
Welcome to the **AI Resume Analyzer and Smart Job Recommendation System**.

This application uses **Natural Language Processing (NLP)** and **Machine Learning** to:

- 📄 Analyze resume text
- 🤖 Predict the most suitable job role
- 💼 Recommend a matching job
- 🛠 Display required skills
- 🎓 Show education requirements
- 💰 Display salary range
""")

st.divider()

# -------------------------------
# Resume Input
# -------------------------------
resume = st.text_area(
    "Paste Your Resume Here",
    height=250,
    placeholder="Paste your complete resume here..."
)

analyze = st.button("🔍 Analyze Resume")
# -------------------------------
# Resume Analysis
# -------------------------------

if analyze:

    if resume.strip() == "":
        st.warning("⚠️ Please enter your resume before clicking Analyze Resume.")

    else:

        # Convert resume into TF-IDF features
        resume_vector = tfidf.transform([resume])

        # Predict job role
        prediction = model.predict(resume_vector)
        predicted_role = label_encoder.inverse_transform(prediction)[0]

        # Find matching job
        recommendations = job_roles[
            job_roles["Job Title"] == predicted_role
        ]

        st.success("✅ Resume analyzed successfully!")

        st.subheader("🤖 Predicted Job Role")
        st.info(predicted_role)

        if not recommendations.empty:

            recommendation = recommendations.iloc[0]

            st.subheader("💼 Smart Job Recommendation")

            col1, col2 = st.columns(2)

            with col1:
                st.write("**Job Title**")
                st.write(recommendation["Job Title"])

                st.write("**Category**")
                st.write(recommendation["Category"])

                st.write("**Education Requirement**")
                st.write(recommendation["Education Requirement"])

            with col2:
                st.write("**Experience Required**")
                st.write(f"{recommendation['Experience Years']} Years")

                st.write("**Salary Range**")
                st.write(recommendation["Salary Range"])

                st.write("**Required Skills**")
                st.write(recommendation["Required Skills"])

        else:
            st.error("No matching job recommendation found.")
            # -------------------------------
# Additional Information Section
# -------------------------------

st.divider()

st.subheader("📌 About This Project")

st.write("""
This AI Resume Analyzer is developed using:

- Natural Language Processing (NLP)
- TF-IDF Text Vectorization
- Machine Learning Classification
- Streamlit Web Application

The system analyzes resume content and recommends suitable job roles based on skills and experience.
""")

st.divider()

st.caption("Developed as an AI/NLP Internship Project")