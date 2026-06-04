

# VQA Prompts
BASE_VQA = (
    "Answer the following question based only on what you can observe in this image. "
    "Provide a concise, factual answer."
)

CANNOT_ANSWER_SUFFIX = (
    "If the question cannot be answered from this image, respond with 'Cannot answer'."
)

RETURN_ONLY_ANSWER_SUFFIX = "Return only the answer, no other text."

# Navigation Prompts
WORLD_MOVEMENT_DESC = (
    "- **Forward/Backward Movement (`move_forward`, `move_backward`):** "
    "These actions move you horizontally, parallel to the ground (the world XY plane), "
    "in the direction your camera is facing (projected onto the horizontal plane). "
)

CAMERA_MOVEMENT_DESC = (
    "- **Forward/Backward Movement (`move_forward`, `move_backward`):** "
    "These actions move you along the camera's view direction (camera coordinate axis), "
    "which means you will move up or down if the camera is tilted. "
)

# -----------------------------------------------------------------
# 1. Common components (Available Actions)
# -----------------------------------------------------------------

# When action_chunk > 1
AVAILABLE_ACTIONS_CHUNK_GT_1 = """
**AVAILABLE ACTIONS:** {available_actions}
- Each 'move' action translates the camera by {action_step_size} units
- Each 'turn' or 'look' action rotates it by {angle_step_size} degrees
- If you're already at an optimal viewpoint, use 'stop' as the first action
"""

# When action_chunk == 1
AVAILABLE_ACTIONS_CHUNK_EQ_1 = """
**AVAILABLE ACTIONS:** {available_actions}
- Each 'move' action translates the camera by {action_step_size} units
- Each 'turn' or 'look' action rotates it by {angle_step_size} degrees
- Once at an optimal viewpoint, use the 'stop' action
"""

# -----------------------------------------------------------------
# 2. Templates for CoT (Chain-of-Thought)
# -----------------------------------------------------------------

# CoT + multiple actions
COT_INSTRUCTION_CHUNK_GT_1 = """
Based on the user's question, your state, and the observation(s), think step-by-step and then predict a sequence of {action_chunk} actions.

{thinking_process_text}
{available_actions_block}
{output_format_block}
Example response:
{example_response}

Your response:
"""

# CoT + single action
COT_INSTRUCTION_CHUNK_EQ_1 = """
Based on the user's question, your state, and the observation(s), think step-by-step and then choose your next action.
{thinking_process_text}
{available_actions_block}
{output_format_block}
Example response:
{example_response}

Your response:
"""

# CoT + <think> tags + multiple actions
COT_OUTPUT_FORMAT_TAGS_CHUNK_GT_1 = """
**OUTPUT FORMAT:**
You MUST structure your response as follows:
1. First, enclose ALL your reasoning inside <think></think> tags
2. Inside the <think> tags, follow the thinking process steps EXACTLY in order
3. After the closing </think> tag, output ONLY the actions in this format: actions: [action1, action2, ...]
4. Do NOT include any reasoning or explanations outside the <think></think> tags
"""

# CoT + <think> tags + single action
COT_OUTPUT_FORMAT_TAGS_CHUNK_EQ_1 = """
**OUTPUT FORMAT:**
You MUST structure your response as follows:
1. First, enclose ALL your reasoning inside <think></think> tags
2. Inside the <think> tags, follow the thinking process steps EXACTLY in order
3. After the closing </think> tag, output ONLY the action in this format: action: move_forward
4. Do NOT include any reasoning or explanations outside the <think></think> tags
"""

# CoT + no tags + multiple actions
COT_OUTPUT_FORMAT_NO_TAGS_CHUNK_GT_1 = """
**OUTPUT FORMAT:**
Follow the thinking process steps listed above EXACTLY. Address each step in order.
At the very end of your response, on a new line, output exactly {action_chunk} actions in this format:
actions: [action1, action2, action3, ...]
"""

# CoT + no tags + single action
COT_OUTPUT_FORMAT_NO_TAGS_CHUNK_EQ_1 = """
**OUTPUT FORMAT:**
Follow the thinking process steps listed above EXACTLY. Address each step in order.
At the very end of your response, on a new line, output exactly one action in this format:
action: move_forward
"""

# -----------------------------------------------------------------
# 3. Templates for Direct Action (no CoT)
# -----------------------------------------------------------------

# Direct Action + multiple actions
DIRECT_ACTION_INSTRUCTION_CHUNK_GT_1 = """
Based on the user's question, your state, and the observation(s), predict a sequence of {action_chunk} actions to reach the best viewpoint.
{available_actions_block}
**OUTPUT FORMAT:**
Output exactly {action_chunk} actions in this format:
actions: [action1, action2, action3, ...]

Example:
actions: [move_forward, move_forward, turn_right, move_forward, stop]

Your response:
"""

# Direct Action + single action
DIRECT_ACTION_INSTRUCTION_CHUNK_EQ_1 = """
Based on the user's question, your state, and the observation(s), choose the next action to reach the best viewpoint.
{available_actions_block}
**OUTPUT FORMAT:**
Output exactly one action in this format:
action: move_forward

Example:
action: move_forward

Your response:
"""

# -----------------------------------------------------------------
# 4. Templates for Evaluation Prompts
# -----------------------------------------------------------------

# Goal Image
GOAL_IMAGE_PROMPT = """

"""