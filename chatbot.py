import json
import random
import pickle

# Load trained model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Load intents
with open("intents.json", "r") as file:
    data = json.load(file)

print("🤖 Chatbot is running! Type 'bye' to exit.")

while True:
    user_input = input("You: ")

    if user_input.lower() == "bye":
        print("Bot: Goodbye! 👋")
        break

    X_test = vectorizer.transform([user_input])
    prediction = model.predict(X_test)[0]

    for intent in data["intents"]:
        if intent["tag"] == prediction:
            print("Bot:", random.choice(intent["responses"]))
            break
