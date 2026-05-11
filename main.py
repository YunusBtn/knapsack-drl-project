"""Convenience entry point for the knapsack DQN project.

Run from the project root:
    python main.py --episodes 500 --test-size 300 --validation-size 100
"""
from experiments.run_experiments import main


if __name__ == "__main__":
    main()
