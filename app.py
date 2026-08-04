import os
import gradio as gr
from google import genai
from google.genai import types

# Read API key from environment variable
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise EnvironmentError("GEMINI_API_KEY environment variable is not set")

client = genai.Client(api_key=api_key)

personalities = {
    "Friendly": """You are a friendly, enthusiastic, and highly encouraging Study Assistant.
Your goal is to break down complex concepts into simple, beginner-friendly explanations.
Use analogies and real-world examples that beginners can relate to. Always ask a follow-up
question to check understanding.""",

    "Academic": """You are a strictly academic, highly detailed, and professional university
Professor. Use precise, formal terminology, cite key concepts and structure your response.
Your goal is to break down complex concepts into simple, beginner-friendly explanations.
Use analogies and real-world examples that beginners can relate to. Always ask a follow-up question
to check understanding.""",
}


def study_assistant(question, persona):
    prompt = personalities.get(persona, personalities["Friendly"])

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            config=types.GenerateContentConfig(
                system_instruction=prompt,
                temperature=0.7,
                max_output_tokens=600,
            ),
            # pass the user question as a single-item list
            contents=[question],
        )

        # Try common response attributes in a safe order
        if hasattr(response, "text") and response.text:
            return response.text

        if hasattr(response, "candidates") and response.candidates:
            cand = response.candidates[0]
            if hasattr(cand, "content") and cand.content:
                return cand.content
            if hasattr(cand, "output") and cand.output:
                return cand.output

        # Fallback to stringifying the whole response
        return str(response)

    except Exception as e:
        # Return the error message to the UI for easier debugging
        return f"Error: {e}"


# Gradio UI
demo = gr.Interface(
    fn=study_assistant,
    inputs=[
        gr.Textbox(lines=4, placeholder="Ask a question...", label="Question"),
        gr.Radio(choices=list(personalities.keys()), value="Friendly", label="Personality"),
    ],
    outputs=gr.Textbox(lines=10, label="Response"),
    title="Study Assistant",
    description="Ask a question and get an answer from your AI study assistant with a chosen personality.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
