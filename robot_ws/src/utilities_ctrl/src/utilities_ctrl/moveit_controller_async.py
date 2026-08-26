import sys
import rospy
import moveit_commander
import moveit_msgs.msg
import franka_gripper.msg
import actionlib
import yaml
import xml.etree.ElementTree as ET
from utilities_common.constants import(
    COMPLETED_SUCCESSFULLY,
    PLANNING_FAILED,
    EXECUTION_FAILED,
    UNKNOWN_FAULT,
    NON_STATIONARY_ROBOT,
    CLIENT_REQUESTED_CANCEL,
    PANDA_URDF_PATH,
    PANDA_YAML_PATH
)
# Gripper states
from utilities_common.constants import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    GRIPPER_UNDEFINED
)

# Low-level action IDS
from utilities_common.constants import (
    OPENING_GRIPPER,
    GRASPING,
    STOPPING_GRIPPER,
    MOVING_ARM,
    LOW_LEVEL_ACTION_IDS_TO_TEXT
)

# Division to active and inactive states
from utilities_common.constants import (
    INACTIVE_STATES,
    ACTIVE_STATES
)

from utilities_common.constants import (
    GOAL_STATUS_ID_TO_TEXT
)

from utilities_common.constants import GROUP_NAME
from moveit_msgs.msg import ExecuteTrajectoryAction, ExecuteTrajectoryGoal
from moveit_msgs.msg import MoveItErrorCodes
from actionlib_msgs.msg import GoalStatus
from moveit_commander import MoveItCommanderException
from functools import partial

SAFETY_BUFFER_FACTOR_POSITION = 0.02 # relative distance from the hard limit values for joint positions
SAFETY_BUFFER_FACTOR_MOVEMENT = 0.0 # relative distance from the hard limit values for joint velocities and accelerations


class Gripper:
    """
    Gripper class for controlling the Franka Emika Panda gripper. Used as a helper class responsible for gripper motions
    in the MoveItControllerAsync class.
    """
    def __init__(self, controller_done_cb, controller_feedback_cb):
        self.move_client = actionlib.SimpleActionClient('/franka_gripper/move', franka_gripper.msg.MoveAction)
        self.grasp_client = actionlib.SimpleActionClient('/franka_gripper/grasp', franka_gripper.msg.GraspAction)
        self.stop_client = actionlib.SimpleActionClient('/franka_gripper/stop', franka_gripper.msg.StopAction)

        self.move_client.wait_for_server()
        rospy.loginfo("Move gripper client connected")
        self.grasp_client.wait_for_server()
        rospy.loginfo("Grasp client connected")
        self.stop_client.wait_for_server()
        rospy.loginfo("Stop gripper client connected")

        self.controller_done_cb = controller_done_cb
        self.controller_feedback_cb = controller_feedback_cb
        self.pending_closing_goal = None
        self.pending_opening_goal = None

   
    def grasp(self, width=0.05, force=100.0, epsilon_inner=0.05, epsilon_outer=0.05, speed=0.025):
        """
        Docstring for grasp

        Initiates a grasp action with the specified parameters.

        :param width:
            Description: The target width for the gripper (in meters).
            Type: float

        :param force:
            Description: The force to apply during the grasp (in Newtons).
            Type: float

        :param epsilon_inner:
            Description: The allowed deviation for the inner grasping surface (in meters).
            Type: float

        :param epsilon_outer:
            Description: The allowed deviation for the outer grasping surface (in meters).
            Type: float

        :param speed:
            Description: The speed at which to move the gripper during the grasp (in m/s).
            Type: float

        :return:
            Description: True if the grasp was successful, False otherwise.
            Type: bool
        """

        goal = franka_gripper.msg.GraspGoal()
        goal.width = float(width)
        goal.force = float(force)
        goal.epsilon.inner = float(epsilon_inner)  # allowed deviation before grip is considered failed
        goal.epsilon.outer = float(epsilon_outer)
        goal.speed = float(speed)
        if self.is_opening():
            self.stop_opening()
            self.pending_closing_goal = goal
            return        
        self.grasp_client.send_goal(goal,
                                    done_cb=partial(self._on_done, action_id=GRASPING),
                                    feedback_cb=partial(self._on_feedback, action_id=GRASPING))

    def open(self, width=0.8, speed=0.025):
        """
        Docstring for open

        Opens the gripper to a fully open position.

        :return:
            Description: True if the gripper opened successfully, False otherwise.
            Type: bool
        """
        if self.is_closing():
            self.stop_closing()
            self.pending_opening_goal = franka_gripper.msg.MoveGoal(width, speed)
            return
        self.move_client.send_goal(
            franka_gripper.msg.MoveGoal(
                width,
                speed
            ),
            done_cb=partial(self._on_done, action_id=OPENING_GRIPPER),
            feedback_cb=partial(self._on_feedback, action_id=OPENING_GRIPPER)
        )

    def is_moving(self):
        return self.move_client.get_state() in ACTIVE_STATES or self.grasp_client.get_state() in ACTIVE_STATES
    
    def is_closing(self):
        return self.grasp_client.get_state() in ACTIVE_STATES
    
    def is_opening(self):
        return self.move_client.get_state() in ACTIVE_STATES
    
    def stop_closing(self):
        if self.move_client.get_state() in ACTIVE_STATES:
            self.move_client.cancel_goal()
            stop_goal = franka_gripper.msg.StopGoal()
            self.stop_client.send_goal(stop_goal,
                                       done_cb=partial(self._on_done, action_id=STOPPING_GRIPPER),
                                       feedback_cb=partial(self._on_feedback, action_id=STOPPING_GRIPPER))
    def stop_opening(self):
        if self.grasp_client.get_state() in ACTIVE_STATES:
            self.grasp_client.cancel_goal()
            stop_goal = franka_gripper.msg.StopGoal()
            self.stop_client.send_goal(stop_goal,
                                       done_cb=partial(self._on_done, action_id=STOPPING_GRIPPER),
                                       feedback_cb=partial(self._on_feedback, action_id=STOPPING_GRIPPER))



    def stop_and_cancel_goals(self):
        gripper_moving = False
        if self.move_client.get_state() in ACTIVE_STATES:
            gripper_moving = True
            self.move_client.cancel_goal()
        if self.grasp_client.get_state() in ACTIVE_STATES:
            gripper_moving = True
            self.grasp_client.cancel_goal()
        # Sending the stop goal just in case
        stop_goal = franka_gripper.msg.StopGoal()
        self.stop_client.send_goal(stop_goal,
                                   done_cb=partial(self._on_done, action_id=STOPPING_GRIPPER),
                                   feedback_cb=partial(self._on_feedback, action_id=STOPPING_GRIPPER))

        return gripper_moving
        
    def _on_done(self, status, result, action_id):
        if self.pending_opening_goal is not None:
            if action_id == STOPPING_GRIPPER:
                if status == GoalStatus.SUCCEEDED:
                    rospy.loginfo("[moveit_controller:gripper] Gripper closing was stopped succesfully. Sending the gripper-opening goal.\n")
                else:
                    rospy.logwarn(f"[moveit_controller:gripper] Stopping the gripper-closing action finished with status '{GOAL_STATUS_ID_TO_TEXT[status]}' "
                                  f"and result:\n----------\n{result}\n----------\nSending the gripper-opening goal anyway.\n")
                self.move_client.send_goal(
                        self.pending_opening_goal,
                        done_cb=partial(self._on_done, action_id=OPENING_GRIPPER),
                        feedback_cb=partial(self._on_feedback, action_id=OPENING_GRIPPER)
                    )
                self.pending_opening_goal = None
            else:
                rospy.loginfo(f"[moveit_controller:gripper] Received the following action result while waiting for gripper closing to be stopped due to pending "
                              f"gripper-opening request:\naction_id: '{LOW_LEVEL_ACTION_IDS_TO_TEXT[action_id]}'\nstatus: '{status}'\nresult:\n----------\n{result}\n----------\n")
        elif self.pending_closing_goal is not None:
            if action_id == STOPPING_GRIPPER:
                if status == GoalStatus.SUCCEEDED:
                    rospy.loginfo("[moveit_controller:gripper] Gripper opening was stopped succesfully. Sending the gripper-opening goal.\n")
                else:
                    rospy.logwarn(f"[moveit_controller:gripper] Stopping the gripper-opening action finished with status '{GOAL_STATUS_ID_TO_TEXT[status]}' "
                                  f"and result:\n----------\n{result}\n----------\nSending the gripper-closing goal anyway.\n")
                self.move_client.send_goal(
                        self.pending_closing_goal,
                        done_cb=partial(self._on_done, action_id=OPENING_GRIPPER),
                        feedback_cb=partial(self._on_feedback, action_id=OPENING_GRIPPER)
                    )
                self.pending_closing_goal = None
            else:
                rospy.loginfo(f"[moveit_controller:gripper] Received the following action result while waiting for gripper opening to be stopped due to pending "
                              f"gripper-closing request:\naction_id: '{LOW_LEVEL_ACTION_IDS_TO_TEXT[action_id]}'\nstatus: '{status}'\nresult:\n----------\n{result}\n----------\n")

        elif status == GoalStatus.SUCCEEDED:
            self.controller_done_cb(COMPLETED_SUCCESSFULLY, action_id)
        elif status == GoalStatus.ABORTED:
            self.controller_done_cb(EXECUTION_FAILED, action_id)
        elif status == GoalStatus.PREEMPTED:
            self.controller_done_cb(CLIENT_REQUESTED_CANCEL, action_id)
        else:
            self.controller_done_cb(UNKNOWN_FAULT, action_id)

    def _on_feedback(self, feedback, action_id):
        self.controller_feedback_cb(feedback, action_id)

    
class SingleJointLimits:
    """
    Docstring for SingleJointLimits
    
    Class representing the limits for a single joint, including position, velocity, and acceleration limits. Used as
    a helper class in the MoveItControllerAsync class to manage joint constraints.
    """
    def __init__(self, min_position, max_position, max_velocity, max_acceleration):
        self.min_position = min_position
        self.max_position = max_position
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration

class MoveItControllerAsync:
    """
    Docstring for MoveItControllerAsync

    Class offering robot motion planning and execution functionalities using MoveIt. It encapsulates methods for
    moving the robot to target poses, planning waypoints, controlling the gripper, and ensuring joint limit compliance.
    The class should be used as the interface between the orchestrator node implementing the higher-level control logic
    and the actual hardware control.
    """

    def __init__(self, RCN_motion_done_cb, RCN_motion_feedback_cb):
        moveit_commander.roscpp_initialize(sys.argv)

        group_name = GROUP_NAME

        self.robot = moveit_commander.RobotCommander()
        self.scene = moveit_commander.PlanningSceneInterface()
        self.move_group_commander = moveit_commander.MoveGroupCommander(group_name)
        self.eef_link = self.move_group_commander.get_end_effector_link()
        self.plan = moveit_msgs.msg.RobotTrajectory()
        self.gripper = Gripper(controller_done_cb=self.gripper_done_callback,
                               controller_feedback_cb=self.controller_feedback_cb)

        self.move_group_commander.set_max_velocity_scaling_factor(0.1)
        self.move_group_commander.set_max_acceleration_scaling_factor(0.05)

        self.joint_names = self.move_group_commander.get_joints()
        joint_limits_urdf = self.parse_joint_limits_from_urdf(PANDA_URDF_PATH)
        joint_limits_yaml = self.parse_joint_limits_from_yaml(PANDA_YAML_PATH)
        self.joint_limits = self.combine_joint_limits(joint_limits_urdf, joint_limits_yaml)

        self.gripper_state = GRIPPER_UNDEFINED

        # Custom motion execution client (due to move_group_commander not allowing the passing of done/feedback callback functions)
        self.arm_motion_exec_client = actionlib.SimpleActionClient("/execute_trajectory", ExecuteTrajectoryAction)
        self.arm_motion_exec_client.wait_for_server()

        # The callbacks used in my custom robot_control_node
        self.RCN_motion_done_callback = RCN_motion_done_cb
        self.RCN_motion_feedback_callback = RCN_motion_feedback_cb
        self.display_debug_prints = True
        self.velocity_scaling_factor = 1.0
        self.acceleration_scaling_factor = 1.0
        self.use_cartesian_path_retiming = False
        rospy.loginfo("[moveit_controller] Initialized successfully!\n")


    def get_gripper_state(self):
        return self.gripper_state

    def gripper_done_callback(self, error_code, action_id):
        if action_id == OPENING_GRIPPER:
            if error_code == COMPLETED_SUCCESSFULLY:
                self.gripper_state = GRIPPER_OPEN

        elif action_id == GRASPING:
            if error_code == COMPLETED_SUCCESSFULLY:
                self.gripper_state = GRIPPER_CLOSED

        elif action_id == STOPPING_GRIPPER:
            pass

        self.RCN_motion_done_callback(error_code, action_id)

    def controller_feedback_cb(self, feedback, action_id):
        self.RCN_motion_feedback_callback(feedback, action_id)

    def set_cartesian_speed(self, speed):
        self.move_group_commander.limit_max_cartesian_link_speed(speed, self.eef_link)
        rospy.loginfo(f"[moveit_controller] Speed set to {speed} m/s\n")
        return True
    
    def set_scaling_factors(self, vel=1.0, acc=1.0):
        self.move_group_commander.set_max_velocity_scaling_factor(vel)
        self.move_group_commander.set_max_acceleration_scaling_factor(acc)
    
    def parse_joint_limits_from_urdf(self, file_path):
        tree = ET.parse(file_path)
        root = tree.getroot()

        joint_limits = {}

        for joint in root.findall('joint'):
            name = joint.get('name')
            limit = joint.find('limit')
            if limit is not None:
                lower = float(limit.get('lower', 0.0))
                upper = float(limit.get('upper', 0.0))
                velocity = float(limit.get('velocity', 0.0))
                effort = float(limit.get('effort', 0.0))
                joint_limits[name] = {
                    'lower': lower,
                    'upper': upper,
                    'velocity': velocity,
                    'effort': effort
                }
        return joint_limits

    def parse_joint_limits_from_yaml(self, file_path):

        with open(file_path, 'r') as file:
            try:
                yaml_limits = yaml.safe_load(file)["joint_limits"]                    
                return yaml_limits
            except yaml.YAMLError as exc:
                rospy.logerr(exc)
                return {}

    def combine_joint_limits(self, urdf_limits, yaml_limits):
        """
        Docstring for combine_joint_limits

        Combines joint limits from URDF and YAML sources, applying safety buffers to ensure safe operation.

        :param urdf_limits: Joint limits from the URDF file.
            Type: dict

        :param yaml_limits: Joint limits from the YAML file.
            Type: dict

        :return: Combined joint limits with safety buffers applied.
            Type: dict
        """

        final_joint_limits = {}
        for i in range(len(urdf_limits)):
            joint = self.joint_names[i]
            if joint in urdf_limits and joint in yaml_limits:
                min_position = urdf_limits[joint]["lower"]
                max_position = urdf_limits[joint]["upper"]
                max_velocity = urdf_limits[joint]["velocity"]

                if yaml_limits[joint]["has_velocity_limits"]:
                    max_velocity_yaml = yaml_limits[joint]["max_velocity"]
                    if max_velocity_yaml < max_velocity:
                        max_velocity = max_velocity_yaml
                
                if yaml_limits[joint]["has_acceleration_limits"]:
                    max_acceleration = yaml_limits[joint]["max_acceleration"]
                else:
                    max_acceleration = None

            elif joint in urdf_limits:
                min_position = urdf_limits[joint]["lower"]
                max_position = urdf_limits[joint]["upper"]
                max_velocity = urdf_limits[joint]["velocity"]
                max_acceleration = None
            
            elif joint in yaml_limits:
                min_position = None
                max_position = None
                if yaml_limits[joint]["has_velocity_limits"]:
                    max_velocity = yaml_limits[joint]["max_velocity"]
                else:
                    max_velocity = None
                
                if yaml_limits[joint]["has_acceleration_limits"]:
                    max_acceleration = yaml_limits[joint]["max_acceleration"]
                else:
                    max_acceleration = None
            else:
                continue

            # Adding a little safety buffer to all limits
            if max_position and min_position:
                position_buffer = SAFETY_BUFFER_FACTOR_POSITION*abs(max_position - min_position)
                min_position += position_buffer
                max_position -= position_buffer
            if max_velocity:
                velocity_buffer = SAFETY_BUFFER_FACTOR_MOVEMENT*max_velocity
                max_velocity -= velocity_buffer
            if max_acceleration:
                acceleration_buffer = SAFETY_BUFFER_FACTOR_MOVEMENT
                max_acceleration -= acceleration_buffer
            limits_single_joint = SingleJointLimits(min_position, max_position, max_velocity, max_acceleration)
            final_joint_limits[joint] = limits_single_joint
        
        return final_joint_limits
    
    def send_trajectory_async(self, robot_traj):
        goal = ExecuteTrajectoryGoal()
        goal.trajectory = robot_traj
        self.debug_print("(send_trajectory_async) Sending trajectory goal.")
        self.arm_motion_exec_client.send_goal(goal,
                                   done_cb=self._on_arm_motion_exec_done,
                                   feedback_cb=self._on_arm_motion_feedback)
        
    def _on_arm_motion_exec_done(self, status, result):
        if status == GoalStatus.SUCCEEDED and result.error_code.val == MoveItErrorCodes.SUCCESS:
            self.RCN_motion_done_callback(COMPLETED_SUCCESSFULLY, action_id=MOVING_ARM)
        elif status == GoalStatus.ABORTED and result.error_code.val != MoveItErrorCodes.SUCCESS:
            self.RCN_motion_done_callback(EXECUTION_FAILED, action_id=MOVING_ARM)
        elif status == GoalStatus.PREEMPTED:
            self.RCN_motion_done_callback(CLIENT_REQUESTED_CANCEL, action_id=MOVING_ARM)
        else:
            self.RCN_motion_done_callback(UNKNOWN_FAULT, action_id=MOVING_ARM)

    def _on_arm_motion_feedback(self, feedback):
        self.RCN_motion_feedback_callback(feedback, action_id=MOVING_ARM)

    def cancel_execution(self):
        self.arm_motion_exec_client.cancel_goal()
    
    def debug_print(self, msg, level="info"):
        if not self.display_debug_prints:
            return
        txt_to_log = f"[moveit_controller] {msg}\n"
        if level == "info":
            rospy.loginfo(txt_to_log)
        elif level == "warn":
            rospy.logwarn(txt_to_log)
        elif level == "err":
            rospy.logerr(txt_to_log)

    def go_to_ee_pose_target(self, target_pose=None, waypoints=None):
        self.debug_print("Function go_to_ee_pose_target called.")

        if self.robot_is_active():
            rospy.logerr("[moveit_controller: go_to_ee_pose_target] Received a function call while the robot is in active state! The robot needs to be stationary "
                         "and not about to start the next motion before calling this fucntion!\n")
            self.RCN_motion_done_callback(NON_STATIONARY_ROBOT, action_id=MOVING_ARM)
            return
        
        if target_pose is not None and waypoints is None:
            planning_success, plan = self.plan_with_cartesian_waypoints_target([target_pose])
        elif target_pose is None and waypoints is not None:
            planning_success, plan = self.plan_with_cartesian_waypoints_target(waypoints)
        else:
            rospy.logwarn("[moveit_controller: go_to_ee_pose_target] Invalid input arguments! Either target_pose or waypoints needs to be defined and the other "
                          "one needs to be None.\n")
            planning_success = False

        if not planning_success:
            self.debug_print("(go_to_ee_pose_target) Planning failed!", level="warn")
            self.RCN_motion_done_callback(PLANNING_FAILED, action_id=MOVING_ARM)
            return
        
        self.debug_print("(go_to_ee_pose_target) Calling send_trajectory_async().")
        self.send_trajectory_async(plan)

    def check_waypoint_reachability(self, waypoints):
        planning_success, plan = self.plan_with_cartesian_waypoints_target(waypoints)
        self.move_group_commander.clear_pose_targets()
        return planning_success
        
    def retime_trajectory(self, traj_og):
        traj_new = self.move_group_commander.retime_trajectory(
            self.move_group_commander.get_current_state(),
            traj_og,
            velocity_scaling_factor=self.velocity_scaling_factor,
            acceleration_scaling_factor=self.acceleration_scaling_factor,
            algorithm="iterative_time_parameterization",
        )
        return traj_new
    
    def activate_cartesian_path_retiming(self, velocity_scaling_factor, acceleration_scaling_factor):
        self.velocity_scaling_factor = velocity_scaling_factor
        self.acceleration_scaling_factor = acceleration_scaling_factor
        self.use_cartesian_path_retiming = True


    def robot_is_active(self):
        motion_execution_state = self.arm_motion_exec_client.get_state()
        if motion_execution_state in ACTIVE_STATES:
            return True
        elif motion_execution_state in INACTIVE_STATES:
            return False
        else:
            rospy.logwarn(f"[moveit_controller: robot_is_active] Detected unexpected state '{motion_execution_state}' for the last motion execution action goal. "
                          f"Returning 'robot_is_active == True' to avoid simultaneous, conflicting motion execution trials in this unclear state. It is recommended "
                          f"to check what caused this situation.")
            return True
    
    def plan_with_cartesian_waypoints_target(self, waypoints, success_thresh=0.9):

        self.move_group_commander.clear_pose_targets()

        plan, fraction = self.move_group_commander.compute_cartesian_path(waypoints, 0.01)  # waypoints to follow, eef_step
        if fraction < success_thresh:
            return False, None
        
        if self.use_cartesian_path_retiming:
            plan = self.retime_trajectory(plan)

        planning_success, plan = self.validate_plan(plan)
        return planning_success, plan
        
    
    def exceeds_joint_limits(self, joint_trajectory):
        for point in joint_trajectory.points:
            for i in range(len(self.joint_limits)):
                # Limits for the current joint
                joint = self.joint_names[i]
                min_position = self.joint_limits[joint].min_position
                max_position = self.joint_limits[joint].max_position
                max_velocity = self.joint_limits[joint].max_velocity
                max_acceleration = self.joint_limits[joint].max_acceleration
                # Joint values for in the current trajectory point
                position = point.positions[i]
                velocity = point.velocities[i]
                acceleration = point.accelerations[i]

                if max_position and position > max_position or min_position and position < min_position:
                    print(f"Positional joint limits exceeded with {joint}! Joint position {position} out of boundaries ({min_position}, {max_position}).")
                    return True
                if max_velocity and abs(velocity) > max_velocity:
                    print(f"Velocity joint limits exceeded with {joint}! Joint velocity {velocity} exceeds the max velocity {max_velocity}.")
                    return True
                if max_acceleration and abs(acceleration) > max_acceleration:
                    print(f"Acceleration joint limits exceeded with {joint}! Joint acceleration {acceleration} exceeds the max acceleration {max_acceleration}.")
                    return True        
        return False
    
    def slow_down_trajectory(self, plan, scaling_factor):
        for point in plan.joint_trajectory.points:
            point.time_from_start *= 1.0 / scaling_factor
            point.velocities = [v * scaling_factor for v in point.velocities]
            point.accelerations = [a * scaling_factor**2 for a in point.accelerations]
        return plan  

    def go_to_joint_value_target(self, target_joint_values):
        if self.robot_is_active():
            rospy.logerr("[moveit_controller: go_to_joint_value_target] Received a function call while the robot is in active state! The robot needs to be stationary "
                         "and not about to start the next motion before calling this fucntion!\n")
            self.RCN_motion_done_callback(NON_STATIONARY_ROBOT, action_id=MOVING_ARM)
            return
        planning_success, plan = self.plan_with_joint_value_target(target_joint_values)        
        if not planning_success:
            # The goal was never sent to the motion execution server since the planning failed.
            self.RCN_motion_done_callback(PLANNING_FAILED, action_id=MOVING_ARM)
            return
        self.send_trajectory_async(plan)

    def plan_with_joint_value_target(self, target_joint_values):
        self.move_group_commander.clear_pose_targets()
        try:
            self.move_group_commander.set_joint_value_target(target_joint_values)
            error_code, plan, _, _ = self.move_group_commander.plan()
            if error_code == MoveItErrorCodes.SUCCESS:
                planning_success = True
            else:
                planning_success = False
        except MoveItCommanderException: # Target out of boundaries (set_joint_value_target() raises MoveItCommanderException)
            planning_success = False
        
        if not planning_success:
            return False, None
        
        planning_success, plan = self.validate_plan(plan)
        return planning_success, plan
        
    def validate_plan(self, plan, max_iterations=20):
        scaling_down_count = 0
        while True:
            if not self.exceeds_joint_limits(plan.joint_trajectory):
                return True, plan
            elif scaling_down_count > max_iterations:
                rospy.logerr(f"[moveit_controller: validate_plan] Trajectory validation failed: joint limit violation.\n")
                return False, None
            else:
                plan = self.slow_down_trajectory(plan, scaling_factor=0.9)
                scaling_down_count += 1

    def open_gripper(self):
        self.gripper_state = GRIPPER_UNDEFINED
        self.gripper.open()

    
    def grasp(self, width=0.05, force=100.0, epsilon_inner=0.05, epsilon_outer=0.05, speed=0.025):
        self.gripper_state = GRIPPER_UNDEFINED
        self.gripper.grasp(width, force, epsilon_inner, epsilon_outer, speed)
    
    
    def stop(self, arm_only=False):
        arm_moving = False
        if self.arm_motion_exec_client.get_state() in ACTIVE_STATES:
            arm_moving = True
            self.arm_motion_exec_client.cancel_goal()
        if arm_only:
            return arm_moving, self.gripper.is_moving()
        
        gripper_moving = self.gripper.stop_and_cancel_goals()
        return arm_moving, gripper_moving

    def get_current_pose(self):
        pose = self.move_group_commander.get_current_pose().pose
        return pose