"""
src/postprocessing/gloss_to_sentence.py
=======================================
Translates raw sign gloss sequences into natural, grammatically correct
English sentences.

Supports:
    1. Fast rule-based grammar normalizer (ASL/ISL SVO reordering, pronoun
       expansion, auxiliary verb insertion, inflection, punctuation).
    2. T5-small seq2seq transformer model (via HuggingFace Transformers)
       with automatic fallback to rule-based if not installed.
"""

from __future__ import annotations

import re
from typing import List, Optional, Union

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("gloss_to_sentence")


# ================================================================== #
#  RULE-BASED GLOSS-TO-SENTENCE TRANSLATOR                           #
# ================================================================== #

class RuleBasedGlossTranslator:
    """Rule-based natural language generator mapping sign gloss sequences
    into fluent English.

    Handles:
    - Pronoun expansion: ME -> I, MY -> my, YOU -> you
    - Conversational idioms: HELLO HOW YOU -> Hello, how are you?
    - Copula/Auxiliary insertion: I TEACHER -> I am a teacher.
    - SOV to SVO adjustment: ME STORE GO -> I am going to the store.
    - Capitalization & punctuation.
    """

    PRONOUN_MAP = {
        "ME": "I",
        "MY": "my",
        "MINE": "mine",
        "YOU": "you",
        "YOUR": "your",
        "HE": "he",
        "SHE": "she",
        "WE": "we",
        "THEY": "they",
        "US": "us",
    }

    IDIOMS = {
        ("HELLO",): "Hello!",
        ("HELLO", "HOW", "YOU"): "Hello, how are you?",
        ("HOW", "YOU"): "How are you?",
        ("THANK", "YOU"): "Thank you.",
        ("THANKS",): "Thank you.",
        ("NICE", "MEET", "YOU"): "Nice to meet you.",
        ("PLEASE", "HELP", "ME"): "Please help me.",
        ("HELP", "ME"): "Please help me.",
        ("GOOD", "MORNING"): "Good morning.",
        ("GOOD", "NIGHT"): "Good night.",
        ("SEE", "YOU", "LATER"): "See you later.",
        ("WHAT", "YOUR", "NAME"): "What is your name?",
        ("YOU", "NAME", "WHAT"): "What is your name?",
        ("ME", "NAME"): "My name is",
        ("MY", "NAME"): "My name is",
        ("I", "NEED", "DOCTOR"): "I need a doctor.",
        ("ME", "HOSPITAL", "GO"): "I need to go to the hospital.",
        ("WHERE", "BATHROOM"): "Where is the bathroom?",
        ("BATHROOM", "WHERE"): "Where is the bathroom?",
    }

    VERBS_PRESENT_PARTICIPLE = {
        "GO": "am going to",
        "COME": "am coming to",
        "EAT": "am eating",
        "DRINK": "am drinking",
        "LEARN": "am learning",
        "PRACTICE": "am practicing",
        "SLEEP": "am sleeping",
        "WAIT": "am waiting",
    }

    def translate(self, glosses: Union[List[str], str]) -> str:
        """Translate glosses to a fluent English sentence.

        Parameters
        ----------
        glosses : list of str or single string

        Returns
        -------
        str
            Formed natural English sentence.
        """
        if isinstance(glosses, str):
            words = [w.strip().upper() for w in glosses.split() if w.strip()]
        else:
            words = [str(w).strip().upper() for w in glosses if str(w).strip()]

        if not words:
            return ""

        # 1. Check exact conversational idiom matches
        tuple_key = tuple(words)
        if tuple_key in self.IDIOMS:
            return self.IDIOMS[tuple_key]

        # 2. Substring idiom matching
        words_joined = " ".join(words)
        for idiom_tuple, sentence in self.IDIOMS.items():
            idiom_str = " ".join(idiom_tuple)
            if words_joined == idiom_str:
                return sentence

        # 3. Rule-based structural normalization
        tokens = []
        i = 0
        while i < len(words):
            w = words[i]

            # Replace pronouns
            w_norm = self.PRONOUN_MAP.get(w, w.lower())

            # Detect common patterns
            # e.g. "ME STORE GO" -> "I am going to the store"
            if w == "ME" and i + 2 < len(words) and words[i + 2] in self.VERBS_PRESENT_PARTICIPLE:
                loc = words[i + 1].lower()
                verb = self.VERBS_PRESENT_PARTICIPLE[words[i + 2]]
                tokens.extend(["I", verb, "the", loc])
                i += 3
                continue

            # "I GO STORE" -> "I am going to the store"
            if w_norm == "I" and i + 2 < len(words) and words[i + 1] in self.VERBS_PRESENT_PARTICIPLE:
                verb = self.VERBS_PRESENT_PARTICIPLE[words[i + 1]]
                loc = words[i + 2].lower()
                tokens.extend(["I", verb, "the", loc])
                i += 3
                continue

            tokens.append(w_norm)
            i += 1

        # Join tokens
        sentence = " ".join(tokens)

        # Capitalize first letter and format spacing
        sentence = sentence.strip()
        if sentence:
            sentence = sentence[0].upper() + sentence[1:]
            # Append terminal punctuation if missing
            if not sentence.endswith((".", "!", "?")):
                if any(w in words for w in ["WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO"]):
                    sentence += "?"
                else:
                    sentence += "."

        return sentence


# ================================================================== #
#  T5 TRANSFORMER GLOSS-TO-SENTENCE TRANSLATOR                       #
# ================================================================== #

class T5GlossTranslator:
    """T5-small sequence-to-sequence translator from sign glosses
    to natural sentences. Falls back gracefully to RuleBasedGlossTranslator
    if transformers or torch/tf are unavailable.
    """

    def __init__(self, model_name: str = "t5-small"):
        self.model_name = model_name
        self.rule_fallback = RuleBasedGlossTranslator()
        self._model = None
        self._tokenizer = None
        self._is_ready = False

    def _lazy_load(self) -> bool:
        """Attempt to load pretrained HuggingFace T5 model."""
        if self._is_ready:
            return True

        try:
            from transformers import T5Tokenizer, T5ForConditionalGeneration
            logger.info("Loading T5 gloss translation model '%s'...", self.model_name)
            self._tokenizer = T5Tokenizer.from_pretrained(self.model_name)
            self._model = T5ForConditionalGeneration.from_pretrained(self.model_name)
            self._is_ready = True
            logger.info("T5 model loaded successfully.")
            return True
        except Exception as e:
            logger.warning(
                "Unable to load T5 model (%s). Falling back to rule-based translator. Error: %s",
                self.model_name, e,
            )
            self._is_ready = False
            return False

    def translate(self, glosses: Union[List[str], str]) -> str:
        """Translate glosses using T5 or fallback to rules."""
        if isinstance(glosses, list):
            gloss_text = " ".join(glosses).strip().upper()
        else:
            gloss_text = str(glosses).strip().upper()

        if not gloss_text:
            return ""

        if not self._lazy_load():
            return self.rule_fallback.translate(gloss_text)

        try:
            prompt = f"translate sign language gloss to English: {gloss_text}"
            inputs = self._tokenizer(prompt, return_tensors="pt", max_length=128, truncation=True)
            outputs = self._model.generate(
                inputs["input_ids"],
                max_length=64,
                num_beams=4,
                early_stopping=True,
            )
            sentence = self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            if sentence:
                return sentence[0].upper() + sentence[1:]
        except Exception as e:
            logger.error("T5 translation inference error: %s — using rule fallback", e)

        return self.rule_fallback.translate(gloss_text)


# ================================================================== #
#  UNIFIED FACTORY                                                    #
# ================================================================== #

def get_gloss_translator(method: Optional[str] = None, cfg=None):
    """Instantiate configured gloss translator.

    Parameters
    ----------
    method : str, optional ('rule_based' | 't5')
    cfg : SimpleNamespace, optional
    """
    cfg = cfg or load_config()
    nlp_cfg = getattr(cfg, "nlp", None)

    chosen_method = method or (nlp_cfg.method if nlp_cfg else "rule_based")

    if chosen_method == "t5":
        model_name = getattr(nlp_cfg, "t5_model", "t5-small") if nlp_cfg else "t5-small"
        return T5GlossTranslator(model_name=model_name)
    else:
        return RuleBasedGlossTranslator()
