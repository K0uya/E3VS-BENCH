# --- Definitions (values used in the thinking_process list of the YAML config) ---
THINKING_STEP_SCENE_UNDERSTANDING = "SceneUnderstanding"
THINKING_STEP_TARGET_IDENTIFICATION = "TargetIdentification"
THINKING_STEP_COMMONSENSE_REASONING = "CommonsenseReasoning"
THINKING_STEP_SPATIAL_PLANNING = "SpatialPlanning"
THINKING_STEP_PERCEPTUAL_FORECASTING = "PerceptualForecasting"
THINKING_STEP_COLLISION_CHECKING = "CollisionChecking"

# --- 1. Define the "correct order" of all steps ---
ALL_THINKING_STEPS_ORDER = [
    THINKING_STEP_SCENE_UNDERSTANDING,
    THINKING_STEP_TARGET_IDENTIFICATION,
    THINKING_STEP_COMMONSENSE_REASONING,
    THINKING_STEP_SPATIAL_PLANNING,
    THINKING_STEP_PERCEPTUAL_FORECASTING,
    THINKING_STEP_COLLISION_CHECKING,
]

# --- 2. Define the "details" (tag and description) of all steps ---
ALL_STEPS_DETAILS = {
    THINKING_STEP_SCENE_UNDERSTANDING: {
        "tag": "scene_understanding",
        "description": "Carefully observe the current scene, noting the main objects, their attributes, spatial layout, depth, lighting, and occlusions."
    },
    THINKING_STEP_TARGET_IDENTIFICATION: {
        "tag": "target_identification",
        "description": "Identify which object or region in the scene the question refers to and localize it spatially."
    },
    THINKING_STEP_COMMONSENSE_REASONING: {
        "tag": "commonsense_reasoning",
        "description": "Apply commonsense knowledge about the objects and environment to interpret the question's intent and infer missing information."
    },
    THINKING_STEP_SPATIAL_PLANNING: {
        "tag": "spatial_planning",
        "description": "Plan the next optimal viewpoint to gather the needed information, considering occlusions and visibility. Reflect on my current camera pose (position and orientation) relative to the target and the goal viewpoint."
    },
    THINKING_STEP_PERCEPTUAL_FORECASTING: {
        "tag": "perceptual_forecasting",
        "description": "Imagine how the scene would look after moving to the next viewpoint, predicting what new information would become visible to help answer the question."
    },
    THINKING_STEP_COLLISION_CHECKING: {
        "tag": "collision_checking",
        "description": "Ensure that the planned movement to the next viewpoint avoids collisions with objects in the environment."
    },
}