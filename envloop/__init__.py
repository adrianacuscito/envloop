"""envloop: agent-generated RL environments, verified before they reach training."""
from .spec import EnvSpec, Bonus
from .env import GridEnv
from .validate import validate, Report
from .generators import ProceduralGenerator, LLMGenerator
from .train import q_learning
from .loop import generate_valid, curriculum

__all__ = ["EnvSpec", "Bonus", "GridEnv", "validate", "Report", "ProceduralGenerator",
           "LLMGenerator", "q_learning", "generate_valid", "curriculum"]
