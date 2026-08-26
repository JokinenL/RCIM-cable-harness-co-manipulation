#!/usr/bin/env python3
import rospy
from std_msgs.msg import String
import os
import rospkg
import tempfile
import subprocess



PIPER_BIN_PATH_RELATIVE = "tools/piper_tts/piper/piper"
VOICE_MODEL_PATH_RELATIVE = "tools/piper_tts/models/en_US-amy-medium.onnx"


class TextToSpeechConverter:

    def __init__(self):
        self.sub = rospy.Subscriber('/robot_speech', String, self.robot_speech_callback)
        rospy.loginfo(f"TTS node initialized successfully\n")
        self.piper_bin_path = self.get_path(pkg_name="speech_interface", item_path_relative=PIPER_BIN_PATH_RELATIVE)
        self.voice_model_path = self.get_path(pkg_name="speech_interface", item_path_relative=VOICE_MODEL_PATH_RELATIVE)

    def get_path(self, pkg_name, item_path_relative):
        rospack = rospkg.RosPack()
        pkg_path = rospack.get_path(pkg_name)
        item_path_absolute = os.path.join(pkg_path, item_path_relative)
        return item_path_absolute

    def speak(self, text):
        # create temporary wav file
        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

        try:
            # run piper
            subprocess.run(
                [self.piper_bin_path, "--model", self.voice_model_path, "--output_file", wav_path],
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE
                )

            # play audio
            subprocess.run(
            ["aplay", wav_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE
            )
        except Exception as e:
            print("Error during speech synthesis or playback:", str(e))
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

    def robot_speech_callback(self, msg):
        text = msg.data
        rospy.loginfo(f"[robot_speech_callback] Saying: {text}\n")
        self.speak(text)

    def spin(self):
        rospy.spin()

def main():
    rospy.init_node("tts_node")
    tts_converter = TextToSpeechConverter()
    tts_converter.spin()


if __name__ == "__main__":
    main()

