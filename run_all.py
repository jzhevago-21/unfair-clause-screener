"""Run every step in order: python run_all.py"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ["tests/test_basics.py"],
    ["src/step1_prepare_data.py"],
    ["src/step2_embed.py"],
    ["src/step3_tune.py"],
    ["src/step4_test.py"],
    ["src/extra_length_check.py"],
    ["src/step5_report.py"],
    ["src/check_readme.py"],
]

for step in STEPS:
    print(f"\n=== {step[0]} ===", flush=True)
    subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
print("\nAll steps finished.")
