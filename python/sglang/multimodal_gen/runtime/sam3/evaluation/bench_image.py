"""Benchmark one explicitly selected SAM3 image case through HTTP."""

if __package__:
    from .runner import main
else:
    from runner import main

if __name__ == "__main__":
    main("image")
