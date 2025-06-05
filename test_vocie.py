import pyaudio

p = pyaudio.PyAudio()

try:
    stream = p.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=16000,
                    input=True,
                    frames_per_buffer=1024)
    print("Microphone access OK!")
    stream.close()
except Exception as e:
    print("Microphone access error:", e)

p.terminate()
