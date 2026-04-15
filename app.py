from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

def analyze_resume(resume, job_desc):
    documents = [resume, job_desc]

    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(documents)

    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])

    score = round(similarity[0][0] * 100, 2)

    resume_words = set(resume.lower().split())
    job_words = set(job_desc.lower().split())

    missing_skills = job_words - resume_words

    return score, list(missing_skills)[:10]


@app.route('/', methods=['GET', 'POST'])
def index():
    score = None
    missing = []

    if request.method == 'POST':
        resume = request.form['resume']
        job_desc = request.form['job_desc']

        score, missing = analyze_resume(resume, job_desc)

    return render_template('index.html', score=score, missing=missing)


if __name__ == "__main__":
    app.run(debug=True)
