"""Entry point: python -m aichar [config_path]"""
import sys

from aichar.app import main

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "config/settings.yaml")
