import sys

from scripts.strong_baseline import main


if __name__ == "__main__":
    if "--help" in sys.argv and "--mode" not in sys.argv:
        print("Additional research mode: --mode research --help (legacy direct mode is the default).")
    if "--mode" in sys.argv:
        index = sys.argv.index("--mode")
        if sys.argv[index + 1:index + 2] == ["research"]:
            del sys.argv[index:index + 2]
            from scripts.iterative_strong import main
    main()
