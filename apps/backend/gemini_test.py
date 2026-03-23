import os
import time
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

api_key = os.environ.get("GEMINI_API_KEY")
model_name = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")

if not api_key or api_key == "your_gemini_api_key_here":
    print("Error: Please set a valid GEMINI_API_KEY in the .env file at the project root.")
    exit(1)

genai.configure(api_key=api_key)
try:
    model = genai.GenerativeModel(model_name)
except Exception as e:
    print(f"Error initializing model '{model_name}': {e}")
    exit(1)

# 5 ASL words forming a sentence
tokens = ["HI", "MY", "NAME", "CHRIS", "NICE_MEET_YOU"]

prompt = (
    "You are an expert ASL to English translator. "
    "Convert the following exact sequence of raw ASL gloss tokens into a natural, grammatically correct English sentence. "
    "Respond ONLY with the final translated English sentence, nothing else.\n\n"
    f"ASL Glosses: {' '.join(tokens)}\n"
)

print(f"🚀 Testing Gemini API")
print(f"Model ID: {model_name}")
print(f"Input ASL Glosses: {' '.join(tokens)}")
print("-" * 50)

start_time = time.time()

try:
    response = model.generate_content(prompt)
    elapsed = time.time() - start_time
    
    english = response.text.strip().replace('\n', ' ')
    print(f"✅ Translation Result: {english}")
    print(f"⏱️ Time Taken: {elapsed:.3f} seconds")
    print("-" * 50)
    
except Exception as e:
    print(f"❌ Gemini API failure: {e}")
