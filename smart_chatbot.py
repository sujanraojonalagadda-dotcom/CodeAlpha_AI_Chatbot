import nltk
import string
import random
import tkinter as tk
from tkinter import scrolledtext
from PIL import Image, ImageTk
import pyttsx3

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Downloads
nltk.download('punkt')
nltk.download('stopwords')

engine = pyttsx3.init()

# Knowledge
data = [
    "what is ai", "Artificial Intelligence is the simulation of human intelligence",
    "what is python", "Python is a programming language",
    "what is machine learning", "Machine learning is a subset of AI",
    "who are you", "I am your AI assistant chatbot"
]

fallback = [
    "I am not sure, try asking differently.",
    "Interesting question!",
    "I am still learning."
]

# Preprocess
def preprocess(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    words = nltk.word_tokenize(text)
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

questions = data[0::2]
answers = data[1::2]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform([preprocess(q) for q in questions])

def chatbot_response(user_input):
    user_input = preprocess(user_input)
    user_vec = vectorizer.transform([user_input])
    sim = cosine_similarity(user_vec, X)
    idx = sim.argmax()
    if sim[0][idx] < 0.2:
        return random.choice(fallback)
    return answers[idx]

# Typing animation
def type_text(text):
    chat_box.insert(tk.END, "Bot: ", "bot")
    for char in text:
        chat_box.insert(tk.END, char, "bot")
        chat_box.update()
        root.after(15)
    chat_box.insert(tk.END, "\n\n")
    chat_box.yview(tk.END)

# Send message
def send_message():
    user_input = entry.get()
    if user_input.strip() == "":
        return

    chat_box.insert(tk.END, "You: " + user_input + "\n", "user")
    chat_box.insert(tk.END, "Bot: Thinking...\n", "bot")
    chat_box.update()

    response = chatbot_response(user_input)

    chat_box.delete("end-2l", "end-1l")
    type_text(response)

    engine.say(response)
    engine.runAndWait()

    entry.delete(0, tk.END)

# GUI
root = tk.Tk()
root.title("AI Assistant")
root.geometry("500x720")
root.configure(bg="#343541")

# Image
img = Image.open("bot.png")
img = img.resize((150, 150))
bot_img = ImageTk.PhotoImage(img)

img_label = tk.Label(root, image=bot_img, bg="#343541")
img_label.place(x=180, y=10)

# 🤖 Animation
direction = 1
def animate():
    global direction
    y = img_label.winfo_y()

    if y > 20:
        direction = -1
    elif y < 5:
        direction = 1

    img_label.place(x=180, y=y + direction)
    root.after(50, animate)

animate()

# Chat box
chat_box = scrolledtext.ScrolledText(
    root, wrap=tk.WORD, font=("Arial", 12),
    bg="#444654", fg="white"
)
chat_box.place(x=10, y=170, width=480, height=400)

chat_box.tag_config("user", foreground="#00FFFF")
chat_box.tag_config("bot", foreground="#00FF7F")

# Entry
entry = tk.Entry(
    root, font=("Arial", 14),
    bg="#202123", fg="white", insertbackground="white"
)
entry.place(x=10, y=590, width=380)

# Button
send_btn = tk.Button(
    root, text="Send",
    command=send_message,
    bg="#19c37d", fg="white"
)
send_btn.place(x=400, y=590, width=90)

root.mainloop()