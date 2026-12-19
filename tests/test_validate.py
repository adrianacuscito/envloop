from envloop import Bonus, EnvSpec, ProceduralGenerator, generate_valid, q_learning, validate


def base() -> EnvSpec:
    return EnvSpec(size=5, start=(0, 0), goal=(4, 4), max_steps=40)


def test_clean_env_passes_and_is_learnable():
    spec = base()
    report = validate(spec)
    assert report.ok and report.shortest_path == 8 and report.optimal_reaches_goal
    _, result = q_learning(spec, episodes=300, seed=0)
    assert result.goal_rate == 1.0


def test_walled_in_goal_is_unsolvable():
    spec = base()
    spec.walls = [(3, 4), (4, 3)]
    assert validate(spec).issues[0].startswith("unsolvable")


def test_goal_on_wall_is_schema_error():
    spec = base()
    spec.walls = [(4, 4)]
    assert validate(spec).issues[0].startswith("schema")


def test_positive_step_reward_is_flagged():
    spec = base()
    spec.rewards["step"] = 0.05
    assert any(i.startswith("step_reward") for i in validate(spec).issues)


def test_respawning_bonus_is_a_reward_hack():
    spec = base()
    spec.bonuses = [Bonus((1, 0), 0.3, respawn=True)]
    report = validate(spec)
    assert any(i.startswith("reward_hack") for i in report.issues)
    assert report.optimal_reaches_goal is False


def test_one_time_bonus_is_fine():
    spec = base()
    spec.bonuses = [Bonus((1, 0), 0.3, respawn=False)]
    assert validate(spec).ok


def test_repair_loop_returns_only_valid_envs():
    gen = ProceduralGenerator(seed=3, defect_rate=0.6)
    for d in range(1, 5):
        res = generate_valid(gen, d)
        if res.accepted is not None:
            assert validate(res.accepted).ok


def test_spec_json_round_trip():
    spec = base()
    spec.bonuses = [Bonus((2, 2), 0.1)]
    assert EnvSpec.from_json(spec.to_json()).to_dict() == spec.to_dict()
