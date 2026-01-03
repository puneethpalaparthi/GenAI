import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template
from google import genai
import PyPDF2

# 1. Load environment variables from .env file
load_dotenv()

app = Flask(__name__)

# 2. Retrieve the API Key safely
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("Error: GEMINI_API_KEY not found in .env file")

# Gemini API Client
client = genai.Client(api_key=api_key)

# ==============================
# PDF TEXT EXTRACTION
# ==============================
def extract_text_from_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# ==============================
# ATS ANALYSIS (UI SAFE)
# ==============================
def ats_analysis(resume_text):
    prompt = f"""
    You are a strict ATS (Applicant Tracking System).

    Analyze the resume below and return ONLY in this format:

    SCORE: <number>/100

    CRITICAL_ISSUES:
    - point 1
    - point 2

    MISSING_KEYWORDS:
    - keyword 1
    - keyword 2

    RECOMMENDATIONS:
    - suggestion 1
    - suggestion 2

    RESUME:
    {resume_text}
    """
    
    # Note: Ensure "gemini-2.5-flash" is a valid model name for your account. 
    # If it fails, try "gemini-1.5-flash" or "gemini-2.0-flash-exp".
    response = client.models.generate_content(
        model="gemini-2.0-flash-exp", 
        contents=prompt
    )
    return response.text

# ==============================
# ROUTES
# ==============================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze_resume():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        # Extract resume text
        resume_text = extract_text_from_pdf(file)

        # ATS result
        result = ats_analysis(resume_text)

        return jsonify({"result": result})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": "Failed to analyze resume"}), 500

# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    app.run(debug=True, port=5000)