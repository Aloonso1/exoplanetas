import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load the API key from your .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ ERROR: Could not find GEMINI_API_KEY in your .env file.")
else:
    try:
        genai.configure(api_key=api_key)
        print("✅ API key configured.")
        print("🔍 Finding available models for 'generateContent'...\n")
        
        found_model = False
        for model in genai.list_models():
            if 'generateContent' in model.supported_generation_methods:
                print(f"-> Usable Model Name: '{model.name}'")
                found_model = True
        
        if not found_model:
            print("\n❌ No models found. This might be an issue with your API key permissions.")
        else:
            print("\n✅ Success! Please use one of the names listed above in your main.py file.")
            
    except Exception as e:
        print(f"❌ An error occurred: {e}")