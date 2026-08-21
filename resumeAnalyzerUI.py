import streamlit as st
from utils import extract_pdf, create_vector_text

from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.main {
    background-color: #f8f9fc;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #6c757d;
    font-size: 18px;
    margin-bottom: 35px;
}

.result-box {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #e6e6e6;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------
st.markdown(
    '<div class="title">📄 AI Resume Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Analyze your resume against a job description using AI</div>',
    unsafe_allow_html=True
)


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ Settings")

    model_name = st.selectbox(
        "Select AI Model",
        ["gemma2:2b"]
    )

    st.markdown("---")

    st.info("""
    **How it works**

    1. Upload your resume
    2. Paste the job description
    3. Click Analyze
    4. Get ATS score and improvement suggestions
    """)


# ---------------- INPUT SECTION ----------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Upload Resume")

    resume_file = st.file_uploader(
        "Upload your Resume (PDF)",
        type=["pdf"]
    )


with col2:
    st.subheader("💼 Job Description")

    jd_text = st.text_area(
        "Paste the complete Job Description",
        height=250,
        placeholder="""
Example:

We are looking for a Python Developer with experience in:

• Python
• Machine Learning
• SQL
• FastAPI
• Docker
• Git
• REST APIs
        """
    )


st.markdown("<br>", unsafe_allow_html=True)


# ---------------- ANALYZE BUTTON ----------------
if st.button("🚀 Analyze Resume", use_container_width=True):

    if resume_file and jd_text:

        with st.spinner("🔍 Analyzing your resume... Please wait"):

            # Extract Resume
            resume_text = extract_pdf(resume_file)

            # Combine Resume + JD
            combined_text = f"""
            RESUME:
            {resume_text}

            JOB DESCRIPTION:
            {jd_text}
            """

            # Create Vector Store
            vector_store = create_vector_text(combined_text)

            # Retriever
            retriever = vector_store.as_retriever()

            # Load Ollama Model
            llm = Ollama(
                model=model_name
            )


            # ---------------- PROMPT ----------------
            prompt = ChatPromptTemplate.from_template(
                """
            You are an expert AI Career Coach, ATS Resume Analyst,
            Technical Recruiter, and Placement Mentor.

            Your task is to analyze the candidate's resume against the
            provided Job Description.

            Use the following context:

            {context}

            User Request:

            {question}


            Perform a detailed and realistic analysis.

            IMPORTANT RULES:

            - Do not invent skills that are not present in the resume.
            - Compare the resume directly with the job description.
            - Be honest and critical.
            - Provide practical and actionable suggestions.
            - If information is missing, clearly mention it.
            - ATS score should be an estimate based on skill match,
            keywords, experience, projects, and resume relevance.
            - Keep the analysis structured and easy to understand.


            Provide the response in the following format:


            # 📊 1. ATS SCORE

            Give an estimated ATS compatibility score out of 100.

            Example:

            **Overall ATS Score: 72/100**

            Also provide a breakdown:

            - Skills Match: X/25
            - Keywords Match: X/20
            - Experience Relevance: X/20
            - Projects Relevance: X/15
            - Education/Profile: X/10
            - Resume Structure: X/10


            # 🎯 2. JOB MATCH SUMMARY

            Explain:

            - How well the candidate matches the role
            - Match percentage
            - Whether the candidate is:
            - Strong Match
            - Moderate Match
            - Weak Match

            Provide a short explanation.


            # 💪 3. STRONG MATCHING SKILLS

            List the skills, technologies, tools, and experiences from
            the resume that match the job description.

            Format:

            - Skill → Why it is relevant


            # ⚠️ 4. SKILLS GAP ANALYSIS

            Identify important skills required in the job description
            that are missing or weak in the resume.

            Categorize them as:

            ### High Priority
            Skills essential for the role.

            ### Medium Priority
            Skills that would improve the candidate's profile.

            ### Low Priority
            Nice-to-have skills.


            # 🔑 5. MISSING ATS KEYWORDS

            List important keywords from the Job Description that
            should be included in the resume if the candidate
            actually possesses those skills.

            Format:

            - Keyword
            - Where it can be added:
            - Skills
            - Projects
            - Experience
            - Certifications


            # 📂 6. PROJECT ANALYSIS

            Analyze the candidate's projects.

            For each project:

            - Relevance to the job
            - Technologies used
            - Strength of the project
            - Missing improvements
            - How to describe it better for ATS


            # 📝 7. RESUME IMPROVEMENT SUGGESTIONS

            Provide specific suggestions for:

            - Resume headline
            - Professional summary
            - Skills section
            - Projects section
            - Experience section
            - Certifications
            - ATS keyword optimization

            Give concrete improvements instead of generic advice.


            # 🚀 8. PRIORITY ACTION PLAN

            Give the candidate the top 5 things they should do
            immediately to improve their chances.

            Format:

            1. Highest priority action
            2. Second priority action
            3. Third priority action
            4. Fourth priority action
            5. Fifth priority action


            # 🧠 9. TECHNICAL INTERVIEW QUESTIONS

            Generate 10 technical interview questions based on:

            - Job Description
            - Candidate's current skills
            - Missing skills

            Divide them into:

            ### Beginner
            ### Intermediate
            ### Advanced


            # 📅 10. 30-60-90 DAY UPSKILLING ROADMAP

            Create a realistic roadmap.

            ### First 30 Days
            Skills to learn and concepts to revise.

            ### Next 30 Days
            Projects and practical implementation.

            ### Final 30 Days
            Interview preparation, advanced topics,
            resume improvement, and job applications.


            # 🏁 11. FINAL VERDICT

            Provide:

            - Overall fit for the role
            - Biggest strengths
            - Biggest weaknesses
            - Chances of getting shortlisted
            - Final recommendation

            End with a short motivational message.

            Keep the response professional, clear, practical,
            and specifically personalized to the resume and
            job description.
            """
            )


            # ---------------- RAG CHAIN ----------------
            chain = (
                {
                    "context": retriever,
                    "question": RunnablePassthrough()
                }
                | prompt
                | llm
                | StrOutputParser()
            )


            # Invoke Chain
            response = chain.invoke(
                "Analyze this resume against the job description."
            )


        # ---------------- RESULTS ----------------
        st.success("✅ Resume Analysis Completed!")


        st.markdown(
            '<div class="result-box">',
            unsafe_allow_html=True
        )

        st.markdown(response)

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


    else:

        st.warning(
            "⚠️ Please upload your resume and paste the Job Description."
        )