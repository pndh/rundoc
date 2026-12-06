import sys

USAGE = """rundoc: a doctor that watches ML training runs

  rundoc watch    --file|--cmd|--stdin  --run NAME  [--backend openrouter|mistral|nebius|local|hosted]
  rundoc outcome  RUN LABEL [--from-check N] [--note TEXT]
  rundoc export   OUT.jsonl
  rundoc runs
"""


def cli():
    args = sys.argv[1:]
    cmd = args[0] if args else ""
    if cmd == "watch":
        from .watch import main
        main(args[1:])
    elif cmd == "outcome":
        from .records import outcome
        outcome(args[1:])
    elif cmd == "export":
        from .records import export
        export(args[1:])
    elif cmd == "runs":
        from .records import runs
        runs(args[1:])
    else:
        print(USAGE)


if __name__ == "__main__":
    cli()
