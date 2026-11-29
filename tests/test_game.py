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


def test_retry_rule_rejections_do_not_use_turns():
    from wordle_rl.evaluate import MAX_RETRIES
    # two non-words then a real guess: still on guess 1 when the real guess lands
    seq = iter(["<guess>qqqqq</guess>", "no tag here", "<guess>crane</guess>"])
    recs = play_games(lambda b: [next(seq) for _ in b], ["crane"], verbose=False)
    r = recs[0]
    assert r.won and r.turns_used == 1 and r.replies == 3
    assert r.invalid_reasons == ["not_a_word", "no_guess_tag"]
    assert MAX_RETRIES == 2


def test_retry_cap_uses_up_the_turn():
    recs = play_games(lambda b: ["<guess>qqqqq</guess>"] * len(b), ["crane"], verbose=False)
    r = recs[0]
    s = summarize(recs)
    assert not r.won and r.turns_used == 6 and r.replies == 18
    assert s["invalid_rate"] == 1.0 and s["turns_lost_rate"] == 1.0


def test_prompt_spells_out_positions():
    msgs = build_messages([("slate", feedback("slate", "crane"))], rejected_now=["qqqqq"])
    text = msgs[1]["content"]
    assert "1st S absent" in text and "3rd A correct" in text and "5th E correct" in text
    assert "did not use up a turn" in text and "guess 2 of 6" in text


def _satisfies(word, s):
    """Does `word` agree with everything summarize_constraints says? (independent re-check)"""
    if any(g != "_" and word[i] != g for i, g in enumerate(s["greens"])):
        return False
    for c, n in s["min_count"].items():
        if word.count(c) < n:
            return False
    for c, n in s["exact"].items():
        if word.count(c) != n:
            return False
    for c, pos in s["not_at"].items():
        if any(word[p] == c for p in pos):
            return False
    return True


def test_notes_capture_all_feedback():
    """The teacher's notes summary rules out exactly the words the feedback rules out."""
    import random
    from wordle_rl.game import filter_candidates
    from wordle_rl.prompts import summarize_constraints
    answers = load_words()[0]
    rng = random.Random(0)
    for _ in range(300):
        secret = rng.choice(answers)
        hist = []
        for _ in range(rng.randint(1, 4)):
            g = rng.choice(answers)
            hist.append((g, feedback(g, secret)))
        s = summarize_constraints(hist)
        assert {w for w in answers if _satisfies(w, s)} == set(filter_candidates(answers, hist)), hist


def test_notes_keep_second_copy_and_no_word_lists():
    from wordle_rl.prompts import teacher_notes
    hist = [("cavil", feedback("cavil", "fence")), ("emcee", feedback("emcee", "fence"))]
    notes = teacher_notes(hist, ["fence"], "fence")
    assert "a second E (not 1st, 4th)" in notes, notes
    assert "C (not 1st, 3rd)" in notes, notes
    assert "fit" not in notes.lower()  # no candidate-word lists
