"""
Command-line use of LinguaScope Pro.

    python linguascope_cli.py detect "Bonjour tout le monde"
    python linguascope_cli.py detect --assurance high "Hola"
    python linguascope_cli.py analyze "Kal meeting 5 baje hai, please time pe aana"
    python linguascope_cli.py translate --target English "Ou est la gare ?"
    echo "Guten Morgen" | python linguascope_cli.py detect
    python linguascope_cli.py languages
Add --json for machine-readable output.
"""
import argparse
import json
import sys


def _text(args):
    if args.text:
        return " ".join(args.text)
    data = sys.stdin.read().strip()
    if not data:
        raise SystemExit("Give some text as an argument or on standard input.")
    return data


def main(argv=None):
    from linguascope import analyze_text, detect_language, translate_text
    ap = argparse.ArgumentParser(description="LinguaScope Pro")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("detect", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("text", nargs="*")
        p.add_argument("--assurance", default="standard", choices=["standard", "high", "maximum"])
        p.add_argument("--json", action="store_true")
    p = sub.add_parser("translate")
    p.add_argument("text", nargs="*")
    p.add_argument("--target", default="English")
    p.add_argument("--source", default=None)
    p.add_argument("--json", action="store_true")
    sub.add_parser("languages")
    args = ap.parse_args(argv)

    if args.cmd == "languages":
        from languages import CODE_INFO, LABEL_GROUPS, display_name
        labels = sorted({*(c for c in CODE_INFO if c not in
                           {m for _, ms in LABEL_GROUPS.values() for m in ms}), *LABEL_GROUPS})
        print("\n".join(display_name(l) for l in labels))
        return 0
    text = _text(args)
    if args.cmd == "detect":
        r = detect_language(text, args.assurance)
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=2))
        elif r["reliable"]:
            print(f"{r['language']} ({r['confidence']:.1%})")
        else:
            guesses = ", ".join(f"{n} ({p:.0%})" for n, p in r["top3"])
            print(f"Not sure at '{args.assurance}' assurance. Most likely: {guesses}")
    elif args.cmd == "analyze":
        r = analyze_text(text, args.assurance)
        mix = r["code_mixed"]
        r["code_mixed"] = {k: v for k, v in mix.items() if k != "tokens"} | {
            "tokens": [(t, l) for t, l in mix["tokens"] if l]}
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=2))
        else:
            print(f"Language : {r['language']} ({r['confidence']:.1%}, {'reliable' if r['reliable'] else 'not sure'})")
            print(f"Code-mixed: {'yes - ' + mix['pattern'] if mix['is_code_mixed'] else 'no'}")
            print("Words    : " + " ".join(f"{t}/{l}" for t, l in r["code_mixed"]["tokens"]))
    else:
        r = translate_text(text, source=args.source, target=args.target)
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=2))
        elif r["text"]:
            print(f"{r['text']}   [{r['method']}, confidence {r['confidence'] if r['confidence'] is None else round(r['confidence'], 2)}]")
        else:
            print(r.get("note") or "No reliable translation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
