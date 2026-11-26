"""Slack gateway: carries Slack messages to the SIMXAI agent and replies back.

Pure transport. It talks to the LangGraph server over ``langgraph-sdk`` only and
imports nothing from ``backend/``.
"""
