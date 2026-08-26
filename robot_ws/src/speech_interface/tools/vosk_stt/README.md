The speech transcription (STT) models should be located inside a folder called "models" inside this directory. They are omited from the repository due to their large size. To install the model used in the original version of the system such that the paths defined in the program code stay consistent, run the following in (Linux) terminal:

    cd <path_to_the_repository>/robot_ws/src/speech_interface/tools/vosk_stt/
    mkdir models
    cd models/
    wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
    unzip vosk-model-small-en-us-0.15.zip
    rm vosk-model-small-en-us-0.15.zip
