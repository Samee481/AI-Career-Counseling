import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('stopwords')

career_data = [
    ("I like coding and problem solving", "You could explore software development, data science, or AI research."),
    ("I enjoy designing and creating art", "Consider careers in graphic design, animation, or fashion design."),
    ("I love teaching and helping others learn", "You could be a teacher, corporate trainer, or education consultant."),
    ("I am passionate about sports and fitness", "Consider becoming a fitness trainer, physiotherapist, or sports coach."),
    ("I enjoy writing stories and articles", "You could become a journalist, author, or content writer."),
    ("I like cooking and experimenting with food", "Consider becoming a chef, food critic, or nutritionist."),
    ("I enjoy traveling and exploring new cultures", "Tourism, travel blogging, or international business might suit you."),
    ("I like working with numbers", "You could explore accounting, data analysis, or actuarial science."),
    ("I am good at communication and persuasion", "You might enjoy marketing, sales, or public relations."),
    ("I have strong leadership skills", "Consider project management, entrepreneurship, or corporate leadership roles."),
    ("I am detail-oriented and organized", "Administrative work, quality control, or operations management might suit you."),
    ("I am good at problem solving", "Consider engineering, consulting, or data analysis."),
    ("I am creative and think outside the box", "Design, advertising, or innovation consulting could be a good fit."),
    ("I want a stable job with good pay", "Consider healthcare, engineering, or IT project management."),
    ("I want to make a positive social impact", "Non-profit work, education, or environmental conservation might be ideal."),
    ("I want to work remotely", "Explore freelancing, software development, or digital marketing."),
    ("I want a flexible schedule", "Freelancing, consulting, or creative professions could work for you."),
    ("I want to start my own business", "Consider entrepreneurship, e-commerce, or consultancy."),
]

# Separate questions & answers
questions = [q for q, _ in career_data]
answers = [a for _, a in career_data]

# Create TF-IDF model
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(questions)

def get_career_advice(user_input):
    user_tfidf = vectorizer.transform([user_input])
    similarities = cosine_similarity(user_tfidf, tfidf_matrix).flatten()
    best_match_idx = similarities.argmax()
    return answers[best_match_idx]

if __name__ == "__main__":
    print("💼 Career Counselor Bot (type 'exit' to quit)")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("Goodbye! 👋")
            break
        print("Bot:", get_career_advice(user_input))



