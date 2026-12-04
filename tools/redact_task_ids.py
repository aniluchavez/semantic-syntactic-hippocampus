"""git clean filter: replace recording-session task numbers (e.g. PTYEU_task### -> PTYEU_task###) in the
published copy. Local files keep the real numbers, which the scripts need to find their data."""
import re
import sys

PATTERN = re.compile(r"(?i)(task[ _-]?)\d+")


def redact(text):
    return PATTERN.sub(r"\1###", text)


if __name__ == "__main__":
    sys.stdout.write(redact(sys.stdin.read()))
