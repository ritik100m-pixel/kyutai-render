import gradio as gr
from transformers import pipeline

# Load Kyutai speech-to-text model
pipe = pipeline("automatic-speech-recognition", model="kyutai/stt-1b-en_fr")

# Define function that converts speech to text
def transcribe(audio):
    text = pipe(audio)["text"]
    return text

# Create simple Gradio interface
app = gr.Interface(
    fn=transcribe,
    inputs=gr.Audio(sources=["microphone", "upload"], type="filepath"),
    outputs="text",
    title="Kyutai Speech-to-Text (Render Demo)",
    description="Speak or upload an audio file to get text output."
)

# Launch web app
app.launch(server_name="0.0.0.0", server_port=10000)
