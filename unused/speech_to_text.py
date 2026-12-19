import whisper

model = whisper.load_model("large-v2")

result = model.transcribe(audio = "simple.mp3", language ="hi",task = "tanslate")

print (result["text"])