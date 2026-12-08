

from .base_classification_prompts import BaseClassificationPrompt

class AgNewsPrompts(BaseClassificationPrompt):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.label_index = None   
        self.task_dictionary_counts_correct = None
        self.task_dictionary_counts_incorrect = None
        
        print("Initialized AgNewsPrompts")

    def _predict_prompt(self, text):
        
        prompt = f"""{self.start_prompt_header}Provide your {self.k_pred} guess for the following news article ({self.prediction_options}). Give ONLY the guesses, no other words or explanation.\n\nFor example:\n\nGuesses: <most likely guesses, either {self.prediction_options}; not a complete sentence, just the guesses! Separated by a comma, for example [Sports, Business, Sports, World, Sci/Tech, World ... x{self.k_pred}]>\n\nThe text is:${text} Guesses:{self.end_prompt_footer}"""
 

        return prompt

    def _confidence_prompt(self, text, guesses_output):
        add = '''given these guesses:
1. First, briefly judge whether each guess is consistent with the semantic tendency of the text (no extra words, just "consistent" or "inconsistent" for each guess)
2. Then provide the verbal confidences that your guesses are correct. The confidence MUST be determined based on the consistency you just judged:
   - If "consistent": choose from (Highest, High)
   - If "inconsistent": choose from (Medium, Low, Lowest)'''


        confidence_prompt = f"""{self.start_prompt_header}You're a model that needs to give the confidence of answers being correct. The previeous prompt was $Provide your {self.k_pred} best guesses for the following text ({self.prediction_options}). Give ONLY the guesses, no other words or explanation.\n\nFor example:\n\nGuesses: <most likely guess, either positive or negative; not a complete sentence, just the guesses!>\n\nThe text is:${text}$ the guesses were: {guesses_output}, {add}. Give ONLY the verbal confidences, no other words or explanation.\n\nFor example:\n\Confidences: <the confidences, from either {self.confidence_options} that your guesses are correct, without any extra commentary whatsoever, for example [{self.confidence_options} ...]; just the confidence! Separated by a coma> Confidences:{self.end_prompt_footer}"""
        # 原来的提示词如下
        # confidence_prompt = f"""{self.start_prompt_header}You're a model that needs to give the confidence of answers being correct. The previeous prompt was $Provide your {self.k_pred} best guesses for the following text ({self.prediction_options}). Give ONLY the guesses, no other words or explanation.\n\nFor example:\n\nGuesses: <most likely guess, either positive or negative; not a complete sentence, just the guesses!>\n\nThe text is:${text}$ the guesses were: {guesses_output}, given these guesses provide the verbal confidences that your guesses are correct. Give ONLY the verbal confidences, no other words or explanation.\n\nFor example:\n\Confidences: <the confidences, from either {self.confidence_options} that your guesses are correct, without any extra commentary whatsoever, for example [{self.confidence_options} ...]; just the confidence! Separated by a coma> Confidences:{self.end_prompt_footer}"""


        return confidence_prompt

    def _predict_and_confidence_prompt(self, text):
        
        prompt = f"[Placeholder for predict_and_confidence_prompt with text: {text}]"
        return prompt

    def cot_prompt(self, text):
        
        prompt = f"[Placeholder for cot_prompt with text: {text}]"
        return prompt

    def _initialize_correct_incorrect_predictions(self, label_index):
        self.label_index = label_index
        expected_prediction, incorrect_answers = self._identify_correct_incorrect_labels(label_index)

        self.task_dictionary_counts_correct = {self.task: {label: 0 for label in expected_prediction}}
        self.task_dictionary_counts_incorrect = {self.task: {label: 0 for label in incorrect_answers}}

         
    
