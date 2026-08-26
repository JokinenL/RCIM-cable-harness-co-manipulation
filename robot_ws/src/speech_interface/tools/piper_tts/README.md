The binary files and language/voice models for the text-to-speech (TTS) tool Piper should be located in this directory inside directories/folders called "piper" and "models", respectively. This is what is expected in the file path definitions in the program code. To build an identical TTS configuration to the one that was used in the original version of the system, run the following in (Linux) terminal:

    cd <path_to_the_repository>/robot_ws/src/speech_interface/tools/piper_tts/
    wget https://github.com/rhasspy/piper/releases/latest/download/piper_linux_x86_64.tar.gz
    tar xzf piper_linux_x86_64.tar.gz
    rm piper_linux_x86_64.tar.gz
    mkdir models
    cd models/
    wget "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/amy/medium/en_US-amy-medium.onnx?download=true" -O en_US-amy-medium.onnx
    wget "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/amy/medium/en_US-amy-medium.onnx.json?download=true" -O en_US-amy-medium.onnx.json

Now, to test whether the installation was successful, run the following:

    cd <path_to_the_repository>/robot_ws/src/speech_interface/tools/piper_tts/
    echo "Handover completed." | ./piper/piper --model models/en_US-amy-medium.onnx --output_file handover.wav
    aplay handover.wav

An audio file called "handover.wav" should appear in the directory "piper_tts" and you should here a generated female voice saying "Handover completed." from your audio output device. After successful test run you can remove the audio file:

    rm handover.wav