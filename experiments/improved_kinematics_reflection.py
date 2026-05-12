import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import pybullet_data

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perception.segmentation import get_relative_pixel_error_overhead_and_rgb
from reflection.llm_reflection_agent import LLMReflectionAgent, apply_policy_updates
from utils.gui_status import gui_status
from utils.logger import setup_execution_logger, log_robot_state, log_llm_decision, log_policy_update, log_session_summary

# Optional offline "VLM-like" vision classifier (runs fully offline after training)
USE_OFFLINE_VISION_CLASSIFIER = True
offline_classifier = None

# LLM-driven reflection agent. The backend can be set with LLM_AGENT_BACKEND.
# Primary backend: "ollama" for local Llama models.
USE_LLM_AGENT = os.getenv("USE_LLM_AGENT", "1") == "1"
FORCE_REFLECTION = os.getenv("FORCE_REFLECTION", "0") == "1"
FORCED_REFLECTION_ATTEMPTS = int(os.getenv("FORCED_REFLECTION_ATTEMPTS", "1"))

# ---------------- CONNECT ----------------
# Setup logging
logger, log_file = setup_execution_logger()
logger.info(f"Log file: {log_file}")

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setRealTimeSimulation(0)

p.setPhysicsEngineParameter(numSolverIterations=150)
p.setPhysicsEngineParameter(fixedTimeStep=1 / 240)

# ---------------- PLANE ----------------
plane_id = p.loadURDF("plane.urdf")
p.changeDynamics(plane_id, -1, lateralFriction=1.5)

# ---------------- LOAD ROBOT ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_PATH = os.path.join(BASE_DIR, "urdf", "mycobot_320.urdf")

if USE_OFFLINE_VISION_CLASSIFIER:
    try:
        from perception.offline_vision_classifier import OfflineVisionClassifier

        offline_model_path = os.path.join(
            BASE_DIR, "models", "offline_vlm", "tinycnn_direction.pt"
        )
        offline_classifier = OfflineVisionClassifier(model_path=offline_model_path)
        print("Offline vision classifier loaded:", offline_model_path)
    except Exception as exc:
        offline_classifier = None
        print("Offline vision classifier disabled:", exc)

robot = p.loadURDF(
    URDF_PATH,
    useFixedBase=True,
    flags=p.URDF_USE_INERTIA_FROM_FILE,
)

# ---------------- FIND END EFFECTOR ----------------
ee_index = None
for i in range(p.getNumJoints(robot)):
    if p.getJointInfo(robot, i)[12].decode() == "link6":
        ee_index = i
        break

print("End effector index:", ee_index)

# ---------------- SIMPLE GRIPPER ----------------
gripper = p.createMultiBody(
    baseMass=0.1,
    baseCollisionShapeIndex=p.createCollisionShape(
        p.GEOM_BOX, halfExtents=[0.02, 0.02, 0.01]
    ),
    baseVisualShapeIndex=p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[0.02, 0.02, 0.01],
        rgbaColor=[0.2, 0.2, 0.2, 1],
    ),
)

p.createConstraint(
    robot,
    ee_index,
    gripper,
    -1,
    p.JOINT_FIXED,
    [0, 0, 0],
    [0, 0, 0.04],
    [0, 0, 0],
)

# ---------------- INTELLIGENT CUBE PLACEMENT ----------------
# Smart cube positioning based on robot capabilities and task strategy
import math

def calculate_optimal_cube_position():
    """Calculate optimal cube position for autonomous robot operation"""
    
    # Define reachability constant
    REACHABLE_THRESHOLD = 0.30
    
    # Strategy: Place cube in position that tests different skills
    # while being optimally reachable and challenging
    
    # Define strategic positions within reachable workspace
    strategic_positions = [
        # Front-right area (most common working area)
        (0.20, 0.15),
        # Front-left area  
        (0.20, -0.15),
        # Right side
        (0.15, 0.20),
        # Left side
        (0.15, -0.20),
        # Front-center (easiest)
        (0.25, 0.0),
        # Diagonal positions (more challenging)
        (0.18, 0.18),
        (0.18, -0.18),
    ]
    
    # Select position based on session number for variety
    session_id = hash(time.strftime("%Y%m%d")) % len(strategic_positions)
    base_position = strategic_positions[session_id]
    
    # Add small intelligent variation for learning
    variation_x = np.random.uniform(-0.02, 0.02)  # Small 2cm variation
    variation_y = np.random.uniform(-0.02, 0.02)
    
    optimal_x = base_position[0] + variation_x
    optimal_y = base_position[1] + variation_y
    
    # Ensure still within reachable bounds
    distance = math.sqrt(optimal_x**2 + optimal_y**2)
    if distance > REACHABLE_THRESHOLD * 0.9:
        # Scale down if too far
        scale = (REACHABLE_THRESHOLD * 0.9) / distance
        optimal_x *= scale
        optimal_y *= scale
    
    return optimal_x, optimal_y

# Calculate intelligent cube position
optimal_x, optimal_y = calculate_optimal_cube_position()
cube = p.loadURDF("cube_small.urdf", [optimal_x, optimal_y, 0.02])
print(f"Cube placed at optimal position: ({optimal_x:.3f}, {optimal_y:.3f}, 0.02)")
print(f"Strategic placement for autonomous learning and testing")

# Check if cube is reachable by robot
robot_base_pos = np.array([0, 0, 0])  # Robot base at origin
cube_pos = np.array([optimal_x, optimal_y, 0.02])
distance_from_robot = np.linalg.norm(cube_pos[:2] - robot_base_pos[:2])  # Only X,Y distance

# MyCobot 320 reachability constants
MAX_REACH = 0.32
REACHABLE_THRESHOLD = 0.30  # Conservative threshold for reachability

print(f"Optimal cube distance from robot: {distance_from_robot:.3f}m")
logger.info(f"OPTIMAL PLACEMENT: Cube positioned at ({optimal_x:.3f}, {optimal_y:.3f}) - {distance_from_robot:.3f}m from robot")
p.changeDynamics(
    cube,
    -1,
    lateralFriction=1.5,
    linearDamping=0.4,
    angularDamping=0.4,
    restitution=0.0,
)

# ---------------- INTELLIGENT GOAL SELECTION ----------------
def calculate_optimal_goal_position():
    """Calculate optimal goal position based on cube location and robot strategy"""
    
    # Define reachability constant
    REACHABLE_THRESHOLD = 0.30
    
    # Strategy: Place goal in a position that requires different movement patterns
    cube_angle = math.atan2(optimal_y, optimal_x)
    cube_distance = math.sqrt(optimal_x**2 + optimal_y**2)
    
    # Choose goal position that requires different robot movement
    # Options: opposite side, perpendicular, or same side but different distance
    strategies = [
        # Opposite side (180 degrees)
        lambda: (-optimal_x * 0.7, -optimal_y * 0.7),
        # Perpendicular (90 degrees)
        lambda: (-optimal_y * 0.6, optimal_x * 0.6),
        # Same side but closer
        lambda: (optimal_x * 0.5, optimal_y * 0.5),
        # Diagonal from cube
        lambda: ((optimal_x + optimal_y) * 0.4, (optimal_y - optimal_x) * 0.4),
    ]
    
    # Select strategy based on cube position for variety
    strategy_index = int(abs(cube_angle) * 2) % len(strategies)
    goal_x, goal_y = strategies[strategy_index]()
    
    # Ensure goal is reachable
    goal_distance = math.sqrt(goal_x**2 + goal_y**2)
    if goal_distance > REACHABLE_THRESHOLD * 0.9:
        scale = (REACHABLE_THRESHOLD * 0.9) / goal_distance
        goal_x *= scale
        goal_y *= scale
    
    return goal_x, goal_y

# Calculate intelligent goal position
goal_x, goal_y = calculate_optimal_goal_position()
goal_position = np.array([goal_x, goal_y, 0.02])
print(f"Goal set at strategic position: ({goal_x:.3f}, {goal_y:.3f}, 0.02)")
print(f"Goal distance from robot: {math.sqrt(goal_x**2 + goal_y**2):.3f}m")
logger.info(f"STRATEGIC GOAL: Goal positioned at ({goal_x:.3f}, {goal_y:.3f}) for optimal learning")

# ---------------- CAMERA (DEBUG VIEW) ----------------
p.resetDebugVisualizerCamera(
    cameraDistance=1.2,
    cameraYaw=45,
    cameraPitch=-35,
    cameraTargetPosition=[0.3, 0.1, 0.08],
)

# ---------------- POLICY ----------------
policy = {
    "approach_height": 0.12,
    "grasp_height": 0.03,
    "lift_height": 0.20,
    "release_delay": 60,
    "x_offset": 0.0,
    "y_offset": 0.0,
}

max_retries = 10
retry_count = 0
inject_failure = True
perception_noise_scale = 0.08

# ---------------- SMOOTH MOTION ----------------
def smooth_move(target_pos, steps=300):
    joint_indices = []
    current_positions = []

    for j in range(p.getNumJoints(robot)):
        joint_info = p.getJointInfo(robot, j)
        if joint_info[2] in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]:
            joint_indices.append(j)
            current_positions.append(p.getJointState(robot, j)[0])

    target_positions = p.calculateInverseKinematics(
        robot,
        ee_index,
        target_pos.tolist(),
        maxNumIterations=200,
    )

    for step in range(steps):
        alpha = step / steps

        for idx, joint_index in enumerate(joint_indices):
            interpolated = (
                (1 - alpha) * current_positions[idx]
                + alpha * target_positions[joint_index]
            )

            p.setJointMotorControl2(
                robot,
                joint_index,
                p.POSITION_CONTROL,
                interpolated,
                force=50,  # Reduced force for gentler movement
                positionGain=0.3,  # Softer position control
                velocityGain=0.5,  # Reduced velocity gain
            )

        p.stepSimulation()
        time.sleep(1 / 240)  # Restore proper timing for smooth motion

# ---------------- STATE MACHINE ----------------
state = "plan"
timer = 0
stable_counter = 0
constraint_id = None
last_failure_type = "startup"
last_distance_to_goal = None
attempt_history = []

agent = LLMReflectionAgent(
    backend=os.getenv("LLM_AGENT_BACKEND", "ollama"),
    model=os.getenv("LLM_AGENT_MODEL", "llama3.2-vision"),
    endpoint=os.getenv("LLM_AGENT_ENDPOINT", "http://localhost:11434/api/chat"),
    timeout_s=float(os.getenv("LLM_AGENT_TIMEOUT_S", "60")),
    use_vision=os.getenv("LLM_AGENT_USE_VISION", "0") == "1"
)
if not USE_LLM_AGENT:
    agent.api_key = None
    agent.endpoint = ""

if USE_LLM_AGENT:
    if agent.is_configured():
        print("LLM agent enabled")
        print("Backend:", agent.backend)
        print("Model:", agent.model)
        print("Endpoint:", agent.endpoint)
    else:
        print("LLM agent requested, but configuration is incomplete. Using fallback heuristic.")
else:
    print("LLM agent disabled. Using fallback heuristic.")

if FORCE_REFLECTION:
    print("Force reflection enabled for", FORCED_REFLECTION_ATTEMPTS, "attempt(s)")

# ---------------- LOGGING ----------------
attempt_distances = []
successful_grasp = False
successful_placement = False

while p.isConnected():
    timer += 1
    cube_pos, _ = p.getBasePositionAndOrientation(cube)
    cube_pos = np.array(cube_pos)

    if state == "plan":
        print("\nPlanning attempt", retry_count + 1)
        
        # Check if goal position is reachable
        goal_distance_from_robot = np.linalg.norm(goal_position[:2] - np.array([0, 0]))
        if goal_distance_from_robot > REACHABLE_THRESHOLD:
            print(f"WARNING: Goal position too far from robot!")
            print(f"Goal distance: {goal_distance_from_robot:.3f}m, Max reach: {REACHABLE_THRESHOLD:.3f}m")
            
            # Log unreachable goal
            logger.info(f"UNREACHABLE GOAL: Distance {goal_distance_from_robot:.3f}m exceeds reach {REACHABLE_THRESHOLD:.3f}m")
            
            # Update GUI with unreachable goal status
            gui_status.update_status("Unreachable", f"Goal too far: {goal_distance_from_robot:.3f}m > {REACHABLE_THRESHOLD:.3f}m")
            gui_status.display_status()
            
            # Terminate execution
            state = "done"
            continue
        
        gui_status.update_status("Planning", f"Attempt {retry_count + 1}")
        gui_status.update_metrics(retry_count + 1, last_distance_to_goal)
        gui_status.display_status()
        
        # Log planning state
        log_robot_state(logger, "PLANNING", f"Attempt {retry_count + 1}", retry_count + 1, last_distance_to_goal)

        perceived_cube_pos = cube_pos.copy()
        perceived_cube_pos[0] += policy["x_offset"]
        perceived_cube_pos[1] += policy["y_offset"]

        if inject_failure:
            print("Injecting perception error")
            perceived_cube_pos[0] += np.random.uniform(
                -perception_noise_scale, perception_noise_scale
            )
            perceived_cube_pos[1] += np.random.uniform(
                -perception_noise_scale, perception_noise_scale
            )

        approach_target = perceived_cube_pos.copy()
        approach_target[2] += policy["approach_height"]

        grasp_target = perceived_cube_pos.copy()
        grasp_target[2] += policy["grasp_height"]

        state = "approach"
        timer = 0

    elif state == "approach":
        gui_status.update_status("Approaching", "Moving to grasp position")
        gui_status.display_status()
        log_robot_state(logger, "APPROACHING", "Moving to grasp position", retry_count + 1)
        smooth_move(approach_target)
        state = "descend"
        timer = 0

    elif state == "descend":
        gui_status.update_status("Descending", "Lowering to object")
        gui_status.display_status()
        log_robot_state(logger, "DESCENDING", "Lowering to object", retry_count + 1)
        smooth_move(grasp_target)
        state = "grasp"
        timer = 0

    elif state == "grasp":
        grip_pos = p.getLinkState(robot, ee_index)[0]
        cube_pos, _ = p.getBasePositionAndOrientation(cube)

        dist = np.linalg.norm(np.array(grip_pos) - np.array(cube_pos))
        last_distance_to_goal = float(np.linalg.norm(np.array(cube_pos) - goal_position))

        if (dist < 0.08 and retry_count > 0) or (dist < 0.08 and not inject_failure):
            relative_offset = [
                cube_pos[0] - grip_pos[0],
                cube_pos[1] - grip_pos[1],
                cube_pos[2] - grip_pos[2],
            ]

            constraint_id = p.createConstraint(
                gripper,
                -1,
                cube,
                -1,
                p.JOINT_FIXED,
                [0, 0, 0],
                [0, 0, 0],
                relative_offset,
            )

            p.changeConstraint(constraint_id, maxForce=300)

            print("Object grasped (stable)")
            gui_status.update_status("Grasped", "Object successfully grasped")
            gui_status.display_status()
            log_robot_state(logger, "GRASPED", "Object successfully grasped", retry_count + 1)
            successful_grasp = True
            state = "lift"
            timer = 0

        else:
            print("Grasp failed")
            gui_status.update_status("Failed", "Grasp failed - analyzing error")
            gui_status.display_status()
            log_robot_state(logger, "FAILED", "Grasp failed - analyzing error", retry_count + 1)
            last_failure_type = "grasp_failure"
            state = "analyze"

    elif state == "lift":
        lift_target = cube_pos.copy()
        lift_target[2] += policy["lift_height"]
        smooth_move(lift_target)
        state = "place_above"
        timer = 0

    elif state == "place_above":
        above_goal = goal_position.copy()
        above_goal[2] += policy["approach_height"]
        smooth_move(above_goal)
        state = "lower_to_place"
        timer = 0

    elif state == "lower_to_place":
        place_target = goal_position.copy()
        place_target[2] += 0.025
        smooth_move(place_target)
        state = "release"
        timer = 0

    elif state == "release":
        if timer > policy["release_delay"]:
            if constraint_id is not None:
                p.removeConstraint(constraint_id)
                constraint_id = None
            state = "observe"
            timer = 0
            stable_counter = 0

    elif state == "observe":
        lin_vel, _ = p.getBaseVelocity(cube)
        speed = np.linalg.norm(lin_vel)
        cube_pos, _ = p.getBasePositionAndOrientation(cube)
        distance_to_goal = np.linalg.norm(cube_pos - goal_position)
        last_distance_to_goal = float(distance_to_goal)

        print("Distance:", round(distance_to_goal, 3), "Speed:", round(speed, 3))
        
        # Check if object is properly placed on surface
        cube_z = cube_pos[2]
        surface_z = 0.02  # Height of the surface/plane
        is_on_surface = abs(cube_z - surface_z) < 0.01  # Within 1cm of surface
        
        print(f"Object height: {cube_z:.3f}m, Surface height: {surface_z:.3f}m, On surface: {is_on_surface}")

        # Success criteria: close to goal, low speed, AND on surface
        if distance_to_goal < 0.10 and speed < 0.05 and is_on_surface:
            stable_counter += 1
        else:
            stable_counter = 0

        if stable_counter > 30:  # Stable for 30 frames
            if FORCE_REFLECTION and retry_count < FORCED_REFLECTION_ATTEMPTS:
                print("FORCE_REFLECTION active -> sending successful attempt to reflection")
                attempt_distances.append(distance_to_goal)
                last_failure_type = "forced_reflection"
                state = "analyze"
            else:
                print("SUCCESS -> task completed (object properly placed on surface)")
                successful_placement = True
                print(f"DEBUG: successful_placement set to {successful_placement}")
                print(f"DEBUG: retry_count = {retry_count}")
                state = "done"
                attempt_distances.append(distance_to_goal)

        elif timer > 180:
            attempt_distances.append(distance_to_goal)
            last_failure_type = "placement_failure"
            state = "analyze"

    elif state == "analyze":
        if retry_count >= max_retries:
            print("Max retries reached")
            state = "done"
            continue

        print("\n========== LLM REFLECTION ==========")
        
        # Update GUI to show reflecting status
        gui_status.update_status("Reflecting", "LLM agent analyzing failure and planning next attempt")
        gui_status.display_status()
        log_robot_state(logger, "REFLECTING", "LLM agent analyzing failure and planning next attempt", retry_count + 1)

        error, rgb = get_relative_pixel_error_overhead_and_rgb(
            target_body_id=cube,
            reference_body_id=gripper,
            verbose=False,
        )

        pixel_error_x = 0.0
        pixel_error_y = 0.0
        cube_visible = error is not None
        offline_summary = None
        offline_confidence = None

        if error is None:
            print("Cube not visible -> agent must reason with limited observations")
        else:
            pixel_error_x, pixel_error_y = error

        if offline_classifier is not None:
            try:
                pred = offline_classifier.predict(rgb)
                offline_summary = pred.label
                offline_confidence = float(pred.confidence)
                print(f"OfflineVLM: {pred.label} (conf={pred.confidence:.2f})")
            except Exception as exc:
                print("OfflineVLM prediction failed:", exc)

        scene_info = {
            "failure_type": last_failure_type,
            "retry_count": int(retry_count),
            "cube_visible": bool(cube_visible),
            "pixel_error_x": float(pixel_error_x),
            "pixel_error_y": float(pixel_error_y),
            "distance_to_goal": None if last_distance_to_goal is None else float(last_distance_to_goal),
            "offline_direction_label": offline_summary,
            "offline_direction_confidence": offline_confidence,
        }

        decision = agent.reflect(
            scene_info=scene_info,
            policy=policy,
            rgb=rgb,
            history=attempt_history,
        )

        print("Agent mode:", decision.mode)
        print("Agent explanation:", decision.explanation)
        print("Proposed updates:", decision.updates)
        if decision.confidence is not None:
            print("Agent confidence:", round(decision.confidence, 3))
        
        # Log LLM decision
        log_llm_decision(logger, decision)
        
        # Update GUI with LLM decision
        confidence_str = f"{decision.confidence:.2f}" if decision.confidence is not None else "N/A"
        explanation_str = decision.explanation[:100] + ("..." if len(decision.explanation) > 100 else "")
        llm_summary = f"Mode: {decision.mode} | Confidence: {confidence_str}\nExplanation: {explanation_str}"
        gui_status.update_status("Reflecting", "LLM analysis complete", llm_summary)
        gui_status.display_status()

        old_policy = policy.copy()
        policy = apply_policy_updates(policy, decision.updates)
        log_policy_update(logger, old_policy, policy)
        print("Updated policy:", policy)

        attempt_history.append(
            {
                "retry": int(retry_count),
                "failure_type": last_failure_type,
                "cube_visible": bool(cube_visible),
                "pixel_error_x": float(pixel_error_x),
                "pixel_error_y": float(pixel_error_y),
                "distance_to_goal": None if last_distance_to_goal is None else float(last_distance_to_goal),
                "updates": decision.updates,
                "mode": decision.mode,
            }
        )

        if decision.terminate:
            print("Agent requested termination")
            state = "done"
            continue

        print("====================================\n")

        inject_failure = False
        retry_count += 1
        state = "plan"
        timer = 0

    elif state == "done":
        print("Terminating simulation.")
        # Log session summary with correct success detection
        actual_attempts = retry_count + 1  # Since retry_count starts at 0
        success = successful_placement  # Based on actual task completion
        log_session_summary(logger, actual_attempts, last_distance_to_goal or 0.0, success)
        break

    p.stepSimulation()
    # time.sleep(1 / 240)  # Removed to unlock the simulation frame rate

p.disconnect()

# Close GUI status window
gui_status.close()

# ---------------- PLOT RESULTS ----------------
if attempt_distances:
    attempts = np.arange(1, len(attempt_distances) + 1)
    plt.figure()
    plt.plot(attempts, attempt_distances, marker="o")
    plt.xlabel("Attempt")
    plt.ylabel("Final distance to goal (m)")
    plt.title("Distance to goal vs. attempt with LLM reflection")
    plt.grid(True)
    plt.tight_layout()

    out_dir = os.path.join(BASE_DIR, "data", "plots")
    os.makedirs(out_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    png_path = os.path.join(out_dir, f"distance_vs_attempt_{timestamp}.png")
    csv_path = os.path.join(out_dir, f"distance_vs_attempt_{timestamp}.csv")

    plt.savefig(png_path, dpi=200)
    plt.close()

    with open(csv_path, "w", encoding="utf-8") as file_obj:
        file_obj.write("attempt,final_distance_m\n")
        for attempt_index, distance in zip(attempts.tolist(), attempt_distances):
            file_obj.write(f"{attempt_index},{float(distance)}\n")

    print("Saved plot:", png_path)
    print("Saved data:", csv_path)
