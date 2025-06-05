import whisper
import sounddevice as sd
import numpy as np
import tempfile
import scipy.io.wavfile
from elevenlabs.client import ElevenLabs
from elevenlabs import stream
import ollama
import contrain
import time
import os

class AIVoiceAgent:
    def __init__(self):
        self.client = ElevenLabs(api_key=contrain.ELEVEN_API_KEY)
        self.model = whisper.load_model("base")  # or "tiny", "small", etc.

        self.full_transcript = [
            {"role": "system", "content": "You are a language model called R1 created by Deepseek, answer the questions being asked in less than 300 characters."}
        ]

    def record_audio(self, duration=5, fs=16000):
        print("\n🎙️ Listening...")
        audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
        sd.wait()
        return audio, fs

    def transcribe_audio(self, audio, fs):
        # Create a 'temp' folder in the project directory
        temp_dir = os.path.join(os.getcwd(), "temp")
        os.makedirs(temp_dir, exist_ok=True)
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", dir=temp_dir, delete=False) as f:
                temp_filename = f.name
            # Write audio to file outside context manager to avoid file-locking issues
            scipy.io.wavfile.write(temp_filename, fs, audio)
            result = self.model.transcribe(temp_filename)
            os.unlink(temp_filename)  # Manually delete the file
            return result["text"]
        except PermissionError as e:
            print(f"PermissionError: Could not write to {temp_filename}. Ensure write access to {temp_dir}.")
            raise
        except Exception as e:
            print(f"Error during transcription: {e}")
            raise


    def start_transcription(self):
        while True:
            audio, fs = self.record_audio()
            user_text = self.transcribe_audio(audio, fs)
            print(f"\n🧍User: {user_text}")
            if user_text.strip():
                self.generate_ai_response(user_text)

    def generate_ai_response(self, user_text):
        self.full_transcript.append({"role": "user", "content": user_text})
        print("\n🤖 DeepSeek R:")

        ollama_stream = ollama.chat(
            model="deepseek-r1",
            messages=self.full_transcript,
            stream=True
        )

        text_buffer = ""
        full_text = ""

        for chunk in ollama_stream:
            content = chunk['message']['content']
            text_buffer += content
            print(content, end="", flush=True)

            if text_buffer.endswith('.'):
                audio_stream = self.client.text_to_speech.convert(
                        voice_id="pNInz6obpgDQGcFmaJgB", # Adam pre-made voice
                        model_id="eleven_turbo_v2",         # <- specify the model
                        text=text_buffer,                # <- this is your text input
                    )
                stream(audio_stream)
                full_text += text_buffer
                text_buffer = ""

        if text_buffer:
            audio_stream = self.client.text_to_speech.convert(
                    voice_id="pNInz6obpgDQGcFmaJgB", # Adam pre-made voice
                    model_id="eleven_turbo_v2",         # <- specify the model
                    text=text_buffer,                # <- this is your text input
                )
            stream(audio_stream)
            full_text += text_buffer

        self.full_transcript.append({"role": "assistant", "content": full_text})


# Run the voice agent
ai_voice_agent = AIVoiceAgent()
ai_voice_agent.start_transcription()
