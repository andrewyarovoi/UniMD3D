import os

# Encapsulated logic: Check once upon import
_rank = os.environ.get("RANK")
# Evaluates to True if RANK is not set OR if RANK is "0"
SHOULD_PRINT = _rank is None or _rank == "1"

def conditional_print(*args, **kwargs):
    """Prints only if the current process is the designated rank or local."""
    if SHOULD_PRINT:
        print(*args, **kwargs)