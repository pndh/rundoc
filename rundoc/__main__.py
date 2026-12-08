import sys

USAGE = """rundoc: a doctor that watches ML training runs

  rundoc modal    FILE.py::FN [--run NAME] [--goal TEXT] [--data SAMPLE.jsonl] [--auto-stop [N]] [-- ARGS]
                  (preflight, launch on Modal, watch, stop with a checkpoint, cost + best-checkpoint report)
  rundoc preflight FILE.py[::FN] [--goal TEXT] [--data SAMPLE.jsonl] [--no-llm]   (review before any GPU time)
  rundoc watch    --file|--cmd|--stdin  --run NAME  [--backend ...] [--goal TEXT] [--auto-stop [N]] [--on-fault CMD]
  rundoc outcome  RUN LABEL [--at-step N] [--end-step N] [--censored] [--note TEXT]
  rundoc stop     RUN [--why TEXT]          (trainer with RundocCallback saves a checkpoint and stops)
  rundoc intervene RUN "WHAT CHANGED" [--at-step N]
  rundoc tui      --file|--cmd|--stdin --run NAME [--backend ...]   (one screen: specs, curves, doctor)
  rundoc tui      --run NAME                (attach to a run using RundocCallback)
  rundoc export   OUT.jsonl [--keep-intervened]
  rundoc export-forecast OUT.jsonl [--horizon 100]   (early warning: nan/inf within the next H steps)
  rundoc score
  rundoc runs
"""


def cli():
    args = sys.argv[1:]
    cmd = args[0] if args else ""
    if cmd == "modal":
        from .modal_run import main
        main(args[1:])
    elif cmd == "preflight":
        from .preflight import main
        main(args[1:])
    elif cmd == "watch":
        from .watch import main
        main(args[1:])
    elif cmd == "outcome":
        from .records import outcome
        outcome(args[1:])
    elif cmd == "tui":
        from .tui import main
        main(args[1:])
    elif cmd == "export":
        from .records import export
        export(args[1:])
    elif cmd == "export-forecast":
        from .forecast import export
        export(args[1:])
    elif cmd in ("intervene", "score", "stop"):
        from . import records
        getattr(records, cmd)(args[1:])
    elif cmd == "runs":
        from .records import runs
        runs(args[1:])
    else:
        print(USAGE)


if __name__ == "__main__":
    cli()
