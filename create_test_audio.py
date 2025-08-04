from pydub import AudioSegment

# Create 5 seconds of silence
silent_audio = AudioSegment.silent(duration=5000)  # duration in milliseconds

# Export as wav file
silent_audio.export("test_silence.wav", format="wav")
print("Test audio file 'test_silence.wav' created.")
