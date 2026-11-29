"""wordle_rl: teach a small open-weight LLM to play Wordle with SFT + GRPO."""
from .game import (  # noqa: F401
    ABSENT, PRESENT, CORRECT, MAX_TURNS, SOLVED,
    feedback, fb_to_str, str_to_fb, is_consistent, filter_candidates,
    load_words, is_valid_word,
)
