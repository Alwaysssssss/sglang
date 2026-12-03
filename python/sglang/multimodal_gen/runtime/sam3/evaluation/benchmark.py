"""Run one explicitly selected image or video case from the 35-case RLE profile."""

if __package__:
    from .runner import main
else:
    from runner import main

if __name__ == "__main__":
    main()
