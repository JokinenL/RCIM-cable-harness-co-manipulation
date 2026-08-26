#!/usr/bin/env python3
import json
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import Levenshtein
import rospy
from utilities_common.constants import(
    START_HANDOVER_SEQUENCE_CMD,
    START_CALIBRATION_CMD,
    RESTART_CALIBRATION_CMD,
    STOP_CMD,
    GO_HOME_CMD,
    COMPLETE_HANDOVER_CMD,
    HELLO_CMD,
    SKIP_CALIBRATION_CMD,
    FULL_RESET_CMD,
    RELEASE_CMD,
    FORCE_RELEASE_CMD,
    CONTROLLERS_RESTARTED_CMD,
    SYSTEM_STATUS_CMD,
    HELP_CMD,
    YES_CMD,
    NO_CMD,
)
from custom_msgs.msg import SpeechDetection
import os
import rospkg


PUBLICATION_THRESHOLD = 0.6
IDENT = "\n    "
PRINT_ENDING = "\n-------------------------\n"
MODEL_PATH_RELATIVE = "tools/vosk_stt/models/vosk-model-small-en-us-0.15"


class SpeechToTextConverter:

    def __init__(self):
        self.pub = rospy.Publisher('/speech_commands', SpeechDetection, queue_size=10)
        model_path = self.get_path(pkg_name="speech_interface", item_path_relative=MODEL_PATH_RELATIVE)
        self.model = Model(model_path)
        self.rec = KaldiRecognizer(self.model, 16000)

        self.commands = [
            START_HANDOVER_SEQUENCE_CMD,
            START_CALIBRATION_CMD,
            RESTART_CALIBRATION_CMD,
            STOP_CMD,
            GO_HOME_CMD,
            COMPLETE_HANDOVER_CMD,
            HELLO_CMD,
            SKIP_CALIBRATION_CMD,
            FULL_RESET_CMD,
            RELEASE_CMD,
            FORCE_RELEASE_CMD,
            CONTROLLERS_RESTARTED_CMD,
            SYSTEM_STATUS_CMD,
            HELP_CMD,
            YES_CMD,
            NO_CMD
        ]

        
    def get_path(self, pkg_name, item_path_relative):
        rospack = rospkg.RosPack()
        pkg_path = rospack.get_path(pkg_name)
        item_path_absolute = os.path.join(pkg_path, item_path_relative)
        return item_path_absolute
    
    def callback(self, indata, frames, time, status):
        if self.rec.AcceptWaveform(bytes(indata)):
            result = self.rec.Result()
            result_dict = json.loads(result)
            if 'text' in result_dict:
                recognized_text = result_dict['text']
                if recognized_text:
                    self.process_command(recognized_text)

    def process_command(self, recognized_text):
        best_match = None
        best_ratio = 0.0

        for command in self.commands:
            r = Levenshtein.ratio(recognized_text, command)
            if r > best_ratio:
                best_ratio = r
                best_match = command
        

        if best_ratio >= PUBLICATION_THRESHOLD:  # Threshold for accepting a command
            rospy.loginfo(f"Publishing command"
                          f"{IDENT}Raw detection: {recognized_text}"
                          f"{IDENT}Best match: {best_match}"
                          f"{IDENT}Matching score: {best_ratio}"
                          f"{PRINT_ENDING}")
        else:
            rospy.loginfo(f"Discarding detection"
                          f"{IDENT}Raw detection: {recognized_text}"
                          f"{IDENT}Best match: {best_match}"
                          f"{IDENT}Matching score: {best_ratio}"
                          f"{PRINT_ENDING}")

        # Only publishing, if the detected phrase was likely meant to be a command. Note that the subscriber node can (and probably should) still filter further
        # (with higher confidence threshold) before acting on the best matching command. Filtering out the obvious misrecognitions here helps reduce the number of 
        # "Please repeat" responses from the subscriber node.
        if best_ratio >= PUBLICATION_THRESHOLD:
            detection_msg = SpeechDetection()
            detection_msg.command = best_match
            detection_msg.confidence_score = best_ratio
            self.pub.publish(detection_msg)

    def spin(self):
        with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                               channels=1, callback=self.callback):
            rospy.loginfo(f"Speech interface is listening...{PRINT_ENDING}")
            rospy.spin()

def main():
    rospy.init_node("stt_node")
    stt_converter = SpeechToTextConverter()
    stt_converter.spin()


if __name__ == "__main__":
    main()

