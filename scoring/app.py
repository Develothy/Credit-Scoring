"""Backward compatibility: scoring.app -> scoring.api.app"""
from scoring.api.app import *  # noqa: F401,F403
from scoring.api.app import app  # noqa: F401
