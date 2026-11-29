from wordle_rl.evaluate import play_games, solver_generate_fn, summarize
from wordle_rl.game import feedback, fb_to_str, is_consistent, load_words
from wordle_rl.prompts import build_messages, format_answer, parse_guess
from wordle_rl.rewards import ALL_REWARDS
from wordle_rl.solvers import EntropySolver


def fb(g, s):
    return fb_to_str(feedback(g, s))


def test_basic_feedback():
    assert fb("crane", "crane") == "GGGGG"
    assert fb("crane", "react") == "YYG.Y"
    assert fb("abcde", "fghij") == "....."


def test_duplicate_letters():
    # secret has one E (at the end): the green E uses it up, other E's are absent
    assert fb("geese", "those") == "...GG"
    # secret has two E's: one green, one yellow, the third absent
    assert fb("eerie", "there") == "Y.Y.G"
    # secret has two L's, guess has three
    assert fb("lolly", "allow") == "YYG.."
    # greens are assigned before yellows
    assert fb("sassy", "class") == "YY.G."


def test_consistency():
    hist = [("raise", feedback("raise", "crane"))]
    assert is_consistent("crane", hist)
    assert not is_consistent("raise", hist)


def test_word_lists():
    answers, allowed, allowed_set = load_words()
    assert len(answers) == 2309
    assert set(answers) <= allowed_set


def test_parse_guess():
    assert parse_guess("<notes>x</notes>\n<guess>Crane</guess>") == "crane"
    assert parse_guess("<guess>cranes</guess>") is None
    assert parse_guess("crane") is None
    assert parse_guess("<guess>a</guess><guess>crane</guess>") is None


def test_solver_plays_through_text_interface():
    recs = play_games(solver_generate_fn(EntropySolver()), ["crane", "jazzy", "fluff"])
    s = summarize(recs)
    assert s["win_rate"] == 1.0 and s["invalid_rate"] == 0 and s["consistent_rate"] == 1.0


def test_rewards_rank_good_above_bad():
    import json
    hist = json.dumps([["raise", fb("raise", "crane")]])
    good = [{"content": format_answer("n", "crane")}]
    fits = [{"content": format_answer("n", "brake")}] if is_consistent("brake", [("raise", feedback("raise", "crane"))]) else good
    bad = [{"content": format_answer("n", "zzzzz")}]
    broken = [{"content": "I think CRANE"}]
    comps = [good, fits, bad, broken]
    totals = [0.0] * 4
    for f in ALL_REWARDS:
        for i, v in enumerate(f(None, comps, secret=["crane"] * 4, history=[hist] * 4)):
            totals[i] += v
    assert totals[0] > totals[2] > totals[3] or totals[0] > totals[3]
    assert totals[0] >= totals[1] > totals[2]


def test_prompt_mentions_turn():
    msgs = build_messages([("raise", feedback("raise", "crane"))])
    assert "guess 2 of 6" in msgs[1]["content"]
