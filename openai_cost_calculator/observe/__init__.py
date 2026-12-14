"""Passive, read-only cost observability for AI coding agents.

Usage is read from the agents' own session logs, priced by the existing
pricing engine (:func:`openai_cost_calculator.calculate_cost`), and stored with
the rates that were applied.  No second price table lives here.
"""
