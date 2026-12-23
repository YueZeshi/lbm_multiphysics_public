"""Services layer.

Hard rule: only ``services.bridge`` may touch ``src/LBM``. Everything else
talks to the filesystem, the docs tree, or child processes.
"""
