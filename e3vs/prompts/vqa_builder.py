import jinja2
from . import templates # the static parts of the prompt (see below)

# Initialize the template engine
# (in practice this is done in the Builder's __init__)
env = jinja2.Environment(
    loader=jinja2.FileSystemLoader('e3vs/prompts/templates/'),
    trim_blocks=True, # automatically remove the newline after a tag
    lstrip_blocks=True # automatically remove whitespace before a tag
)

class VQAPromptBuilder:
    
    def __init__(self, config):
        self.config = config
        self.system_template = env.get_template('vqa_system.j2')
        
        # Delegate the complex logic to smaller "component builders"
        self.cannot_answer_builder = _CannotAnswerDescriptionBuilder(self.config)

    def build_system_prompt(self) -> str:
        """
        Assemble the main system prompt.
        """
        # 1. Each component builder runs its logic based on config and
        #    produces the corresponding text "component"
        cannot_answer_desc = self.cannot_answer_builder.build()
        
        # 2. Insert the components into the Jinja2 template and render the final prompt
        return self.system_template.render(
            include_cannot_answer=cannot_answer_desc
        )

    def build_user_prompt(self, question: str) -> str:
        """
        Build the user prompt.
        """
        return f"Question: {question}"


class _CannotAnswerDescriptionBuilder:
    def __init__(self, config):
        self.config = config

    def build(self) -> str:
        """
        Construct the VQA system prompt based on configuration.
        """
        cannot_answer_desc = ""
        if self.config["allow_cannot_answer"]:
            cannot_answer_desc = templates.CANNOT_ANSWER_SUFFIX
        
        return cannot_answer_desc

