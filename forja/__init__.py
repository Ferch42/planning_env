"""Forja: domínio de fabricação em grade grande, com mapa escondido.

Mundo parcialmente conhecido em dois níveis: posição na grade (numérico) e
fatos simbólicos das regiões (escondidos), ligados por eventos.
"""
from .world import WorldParams, World, generate
from .recipes import RecipeBook, RECIPES, RESOURCES
from .knowledge import Knowledge
from .env import ForjaEnv

__all__ = ["WorldParams", "World", "generate", "RecipeBook", "RECIPES",
           "RESOURCES", "Knowledge", "ForjaEnv"]
